"""Finish the plan with measured cost, bounded diagnostics and one evidence branch."""
from __future__ import annotations
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]
from research.skill_recovery import common, teacher_feature_bridge as bridge
from research.skill_recovery import cycle_control, rollout
from research.fte_followup import correction, replication

DEFAULT_RUN = ROOT / 'runs/fte_followup_20261008'
BRIDGE_RUN = ROOT / 'runs/fte_bridge_20261007'
DEV_RUN = ROOT / 'runs/fte_bridge_20261007_dev'
SECOND_RUN = ROOT / 'runs/fte_bridge_seed6102_20261008'
LABEL_RUN = ROOT / 'runs/rbc_relabel_20261007'
CORRECTION_RUN = ROOT / 'runs/fte_correction_20261008'


def choose_branch(result):
    summary = result['summary']
    if summary['fte6']['valid'] != 20 or summary['old_bc']['valid'] != 20:
        raise ValueError('a branch decision requires all 20 paired developmental resets')
    if 'teacher' in summary and summary['teacher']['valid'] != 20:
        raise ValueError('all 20 same-reset teacher comparisons must finish')
    if summary['fte6']['successes'] >= 10 and summary['fte6']['successes'] > summary['old_bc']['successes']:
        return 'SECOND_SEED'
    rows = result['rows']['fte6']
    if any(row['success'] for row in rows) and any(
        not row['success'] and (row.get('ee_block_contact') or row.get('reached_near')) for row in rows):
        return 'STUDENT_STATE_CORRECTION'
    return 'CLOSE_NO_SUPPORTED_EXTENSION'


class Cycle:
    def __init__(self, run, note):
        self.run_dir = Path(run)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.note = note
        self.path = self.run_dir / 'FOLLOWUP_STATE.json'
        self.state = common.read_json(self.path) if self.path.exists() else {
            'schema': 'fte-followup-state-v1', 'stages': {}, 'created_utc': common.now_utc(),
            'user_authorization': note, 'status': 'READY'}

    def save(self):
        common.write_json(self.path, self.state)

    def stopped(self):
        return (self.run_dir / 'STOP').exists() or (ROOT / 'STOP').exists()

    def stage(self, name, module, args, run, receipt):
        run, receipt = Path(run), Path(receipt)
        existing = self.state['stages'].get(name)
        if existing and existing['status'] == 'COMPLETE':
            if common.sha256_file(receipt) != existing['receipt_sha256']:
                raise ValueError(f'completed receipt drift: {name}')
            return True
        if self.stopped():
            self.state['status'] = 'PAUSED'
            self.save()
            return False
        log = self.run_dir / 'logs' / f'{name}.log'
        log.parent.mkdir(exist_ok=True)
        command = [sys.executable, '-u', '-B', '-m', module, *map(str, args)]
        with log.open('a', encoding='utf-8') as output:
            output.write('\n'+common.now_utc()+' '+ ' '.join(command)+'\n')
            output.flush()
            child = subprocess.Popen(command, cwd=ROOT, stdout=output, stderr=subprocess.STDOUT)
            self.state.update(status='RUNNING', current_stage=name, child_pid=child.pid,
                              current_run=str(run))
            self.save()
            while child.poll() is None:
                common.write_json(self.run_dir / 'heartbeat.json', {
                    'status': 'RUNNING', 'stage': name, 'child_pid': child.pid,
                    'updated_utc': common.now_utc()})
                if self.stopped() and run.exists() and not (run / 'STOP').exists():
                    cycle_control.request_pause(run, note='followup pause', stage=name)
                time.sleep(1)
        status = ('FAILED' if child.returncode else
                  'BUDGET_EXHAUSTED' if (run / 'BUDGET_EXHAUSTED.json').exists() else
                  'PAUSED' if (run / 'STOP').exists() or (run / 'PAUSE_REQUEST.json').exists() else
                  'COMPLETE' if receipt.is_file() else 'FAILED_MISSING_RECEIPT')
        record = {'status': status, 'run': str(run), 'receipt': str(receipt),
                  'log': str(log), 'returncode': child.returncode, 'updated_utc': common.now_utc()}
        if status == 'COMPLETE':
            record['receipt_sha256'] = common.sha256_file(receipt)
        self.state['stages'][name] = record
        self.state['status'] = status if status != 'COMPLETE' else 'RUNNING'
        self.save()
        return status == 'COMPLETE'

    def gpu_stage(self, name, command, run, cap, receipt, extra=()):
        return self.stage(name, 'research.skill_recovery.teacher_feature_bridge',
            [command, '--run', run, '--cap-hours', cap, '--user-note', self.note, *extra],
            run, Path(run)/receipt)

    def finish(self):
        result = common.read_json(DEV_RUN / 'DEV_CLOSED_LOOP.json')
        selected = choose_branch(result)
        decision = {'branch': selected, 'development_result_sha256': common.sha256_file(DEV_RUN/'DEV_CLOSED_LOOP.json'),
                    'summary': result['summary'], 'only_one_conditional_branch': True,
                    'registered_max_total_hours': 12, 'reason':
                    'At least 10/20 and stronger than old BC: replicate seed first.' if selected == 'SECOND_SEED' else
                    'Observed successes plus contact/near-goal failures: test student-state correction.'
                    if selected == 'STUDENT_STATE_CORRECTION' else
                    'No completed behavioral signal supports an extension at this version.'}
        decision_path = self.run_dir/'BRANCH_DECISION.json'
        if decision_path.exists() and common.read_json(decision_path) != decision:
            raise ValueError('conditional branch decision drift')
        common.write_json(decision_path, decision)
        self.state['branch'] = selected
        self.save()
        if not self.gpu_stage('resident_cost', 'cost', BRIDGE_RUN, .25, 'FTE_BRIDGE_COST.json'):
            return
        if not self.gpu_stage('action_sensitivity', 'perturb', BRIDGE_RUN, .5, 'FTE_ACTION_PERTURBATION.json'):
            return
        if selected == 'SECOND_SEED':
            if not self.stage('prepare_second_seed', 'research.fte_followup.replication',
                ['--source', BRIDGE_RUN, '--run', SECOND_RUN], SECOND_RUN, SECOND_RUN/'REPLICATION_INPUTS.json'):
                return
            if not self.gpu_stage('second_pilot', 'train', SECOND_RUN, .5, 'RESULT_FTE_PILOT.json', ['--stage','pilot']):
                return
            pilot = common.read_json(SECOND_RUN/'RESULT_FTE_PILOT.json')
            if not all(pilot['fit_screen'][key]['below'] for key in ('coord_mae_mm','lane_l2_p95_mm')):
                self.state['status'] = 'CLOSED_SECOND_SEED_PILOT_UNDERFIT'
                self.save()
                return
            if not self.gpu_stage('second_full', 'train', SECOND_RUN, 1, 'RESULT_FTE_FULL.json', ['--stage','full']):
                return
            if not self.gpu_stage('second_train_states', 'closed-loop-train', SECOND_RUN, .5,
                                  'FTE_CLOSED_LOOP_TRAIN_INITIAL_STATES.json'):
                return
            if common.read_json(SECOND_RUN/'FTE_CLOSED_LOOP_TRAIN_INITIAL_STATES.json')['successes'] == 0:
                self.state['status'] = 'CLOSED_SECOND_SEED_NO_TRAIN_STATE_ABILITY'
                self.save()
                return
            target = ROOT / 'runs/fte_bridge_seed6102_20261008_dev'
            if not self.stage('second_dev', 'research.skill_recovery.rollout',
                ['dev-eval','--fte6-run',SECOND_RUN,'--resets',20,'--condition','home',
                 '--mode','h6','--run',target,'--cap-hours',1,'--user-note',self.note],
                 target,target/'DEV_CLOSED_LOOP.json'):
                return
        elif selected == 'STUDENT_STATE_CORRECTION':
            if not self.stage('in_situ_queries', 'research.skill_recovery.relabel',
                ['collect','--student','fte6','--fte6-run',BRIDGE_RUN,'--run',LABEL_RUN,
                 '--cap-hours',1,'--user-note',self.note],LABEL_RUN,LABEL_RUN/'RELABEL_RECEIPT.json'):
                return
            for action, cap, receipt in [('cache',.25,'CORRECTION_FEATURES.npz'),
                                        ('train',1,'student_state_correction/RESULT_CORRECTION.json')]:
                if not self.stage('correction_'+action, 'research.fte_followup.correction',
                    [action,'--run',CORRECTION_RUN,'--cap-hours',cap,'--user-note',self.note],
                    CORRECTION_RUN,CORRECTION_RUN/receipt):
                    return
            if not self.correction_eval():
                return
        self.state['status'] = 'PLAN_FLOW_COMPLETE'
        self.save()

    def correction_eval(self):
        run = ROOT / 'runs/fte_correction_20261008_dev'
        path = run / 'DEV_CLOSED_LOOP.json'
        return self.stage('correction_dev', 'research.fte_followup.cycle',
            ['evaluate-correction','--run',run,'--user-note',self.note],run,path)


def evaluate_correction(run, note):
    contract = common.read_json(CORRECTION_RUN/'CORRECTION_CONFIG.json')
    models = {}
    for name, arm_run in [('fte6_original',BRIDGE_RUN),
        ('teacher_only_continuation',CORRECTION_RUN/'teacher_only_continuation'),
        ('student_state_correction',CORRECTION_RUN/'student_state_correction')]:
        config = common.read_json(arm_run/'BRIDGE_CONFIG.json')
        models[name] = {'kind':'fte6','config':config,'checkpoint':bridge.selected_head_checkpoint(arm_run),
                        'run_dir':str(arm_run)}
    with common.worker_session(run, stage='correction-dev', device='cuda'):
        budget = common.StageBudget(run,'correction-dev',1,contract['digest'],note,'correction-dev')
        return rollout.paired_dev_eval(models=models,run=run,resets=20,mode='h6',budget=budget)


def main(argv=None):
    args_list = list(sys.argv[1:] if argv is None else argv)
    if common.detach_entry('research.fte_followup.cycle', args_list, DEFAULT_RUN):
        return 0
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=['run','resume','evaluate-correction'])
    parser.add_argument('--run',default=str(DEFAULT_RUN))
    parser.add_argument('--user-note',required=True)
    args = parser.parse_args(args_list)
    if args.command == 'evaluate-correction':
        evaluate_correction(Path(args.run),args.user_note)
        return 0
    if args.command == 'resume':
        state = common.read_json(Path(args.run)/'FOLLOWUP_STATE.json')
        if common.owner_alive(args.run):
            raise SystemExit('followup owner still alive')
        for record in state['stages'].values():
            if record['status'] == 'PAUSED':
                cycle_control.resume(Path(record['run']), note=args.user_note)
        cycle_control.resume(Path(args.run),note=args.user_note)
    with common.worker_session(args.run, stage='plan-followup'):
        cycle = Cycle(args.run,args.user_note)
        cycle.finish()
        print(json.dumps(cycle.state),flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
