"""Plan E2: retained DDIM-25 teacher generation versus bounded short assistance."""
from __future__ import annotations
import argparse
import json
import sys
import time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT/'src')]
from research.skill_recovery import common, rollout, teacher_feature_bridge as bridge

DEFAULT_RUN = ROOT/'runs/fte_followup_e2_20261008'
BRIDGE_RUN = ROOT/'runs/fte_bridge_20261007'
SCHEDULE = ROOT/'deliverables/ddim25_accelerated_sim_preview/serving_config.json'


class AcceleratedTeacher:
    def __init__(self, device='cuda'):
        from research.deployment_efficiency.g05_teacher_cache import TeacherChunkServer
        from research.deployment_efficiency.g04_runner import apply_scheduler_override
        self.teacher = TeacherChunkServer(bridge.load_protocol(),device=device)
        self.teacher.load()
        self.override = common.read_json(SCHEDULE)['scheduler_override']
        self.applied = apply_scheduler_override(self.teacher.policy,self.override)
        self.device = device
        self.seed = 0
        self.calls = 0

    def begin_episode(self, seed):
        self.seed, self.calls = int(seed), 0

    def chunk(self, window):
        # Own private frame dictionaries: preprocessor mutation cannot affect
        # the policy that resumes after a short teacher assistance.
        frames = [dict(frame,cam_top=np.asarray(frame['cam_top']).copy(),
                              cam_side=np.asarray(frame['cam_side']).copy()) for frame in window]
        result = self.teacher.chunk(frames,seed=self.seed+1009*self.calls)[1:7]
        self.calls += 1
        return result

    def synchronize(self):
        if self.device == 'cuda':
            self.teacher.torch.cuda.synchronize()

    def close(self):
        self.teacher.close()


class ShortRecovery:
    """Only commanded-action stagnation is observed; no privileged task truth."""
    def __init__(self, student, teacher, *, tolerance_m=.002, consecutive=3,
                 cooldown_replans=10, queries_max=8):
        self.student, self.teacher = student, teacher
        self.tolerance_m, self.consecutive = tolerance_m, consecutive
        self.cooldown_replans, self.queries_max = cooldown_replans, queries_max
        self.begin_episode(0)

    def begin_episode(self, seed):
        self.teacher.begin_episode(seed)
        self.previous = None
        self.stagnant = 0
        self.replans = 0
        self.last_query = -self.cooldown_replans
        self.queries = 0
        self.events = []

    def chunk(self, window):
        proposal = np.asarray(self.student.chunk(window),dtype=np.float32)
        if proposal.shape != (6,2) or not np.isfinite(proposal).all():
            raise ValueError('invalid six-action student proposal')
        delta = None if self.previous is None else float(np.linalg.norm(
            proposal-self.previous,axis=-1).max())
        self.stagnant = self.stagnant+1 if delta is not None and delta <= self.tolerance_m else 0
        admitted = (self.stagnant >= self.consecutive and self.queries < self.queries_max
                    and self.replans-self.last_query >= self.cooldown_replans)
        served = self.teacher.chunk(window) if admitted else proposal
        if admitted:
            self.queries += 1
            self.last_query = self.replans
            self.stagnant = 0
        self.events.append({'step':6*self.replans,'teacher_assistance':bool(admitted),
                            'proposal_delta_max_l2_m':delta,'teacher_queries_used':self.queries})
        self.previous = proposal.copy()
        self.replans += 1
        return served

    def synchronize(self):
        self.student.synchronize()
        self.teacher.synchronize()


def freeze(run):
    run = Path(run)
    split = common.read_json(BRIDGE_RUN/'FTE_SPLIT.json')
    selected = bridge._select_replay_episodes(split,4)
    checkpoint = bridge.selected_head_checkpoint(BRIDGE_RUN)
    contract = {'schema':'fte-E2-comparison-v1','plan':'2026-10-07 section 5.E2',
        'models':['fte6','teacher_ddim25','fte6_short_recovery'],
        'initial_states':selected,'selection':'the same four preselected training initial states; all retained',
        'source_head':str(checkpoint),'source_head_sha256':common.sha256_file(checkpoint),
        'bridge_digest':common.read_json(BRIDGE_RUN/'BRIDGE_CONFIG.json')['config_digest'],
        'teacher_schedule':common.read_json(SCHEDULE)['scheduler_override'],
        'teacher_protocol_sha256':common.sha256_file(bridge.PROTOCOL_PATH),
        'short_recovery':{'trigger':'max per-lane commanded-action L2 change <= 2mm for 3 consecutive replans',
                          'cooldown_replans':10,'teacher_queries_max':8,'executed_steps_per_query':6,
                          'uses_privileged_truth_for_trigger':False},
        'steps_max':1000,'horizon':6,'inference_seed':'1000000 + reset_seed, teacher call offset 1009',
        'active_hours_cap':1.,'training_updates':0,'module_sha256':common.sha256_file(__file__),
        'interpretation':'bounded training-state mechanism/route comparison, not independent quality certification'}
    path = run/'E2_CONFIG.json'
    if path.exists() and common.read_json(path) != contract:
        raise ValueError('E2 comparison contract drift')
    if not path.exists():
        common.write_json(path,contract)
    return contract


def execute(run, contract, budget):
    from spatial.backend import RealBackend
    run = Path(run)
    config = common.read_json(BRIDGE_RUN/'BRIDGE_CONFIG.json')
    rows = {name:[] for name in contract['models']}
    for name in contract['models']:
        student = teacher = backend = None
        try:
            backend = RealBackend('cuda')
            if name != 'teacher_ddim25':
                student = bridge.FTE6Server(config,contract['source_head'],device='cuda',run_dir=BRIDGE_RUN)
            if name != 'fte6':
                teacher = AcceleratedTeacher()
            server = student if name == 'fte6' else teacher if name == 'teacher_ddim25' else ShortRecovery(student,teacher)
            for entry in contract['initial_states']:
                key = f"{name}|{entry['episode_id']}"
                saved = common.episode_unit(run,'e2',key)
                if saved:
                    rows[name].append(saved[0])
                    continue
                if budget.exhausted() or (run/'STOP').exists():
                    common.write_json(run/('BUDGET_EXHAUSTED.json' if budget.exhausted() else 'PAUSE_REQUEST.json'),
                                      {'model':name,'episode':entry['episode_id']})
                    return {'status':'PARTIAL','rows':rows}
                seed = 1000000+int(entry['reset_seed'])
                if hasattr(server,'begin_episode'):
                    server.begin_episode(seed)
                started = budget.clock()
                row, arrays = rollout.trajectory(backend,server,
                    condition=common.condition_for_cell(entry['condition']),reset_seed=int(entry['reset_seed']),
                    inference_seed=seed,mode='h6',horizon=6,executed_length=6,record_images=True)
                budget.charge(f'e2:{name}',budget.clock()-started)
                row['episode_id'] = entry['episode_id']
                row['teacher_queries'] = teacher.calls if teacher is not None else 0
                if isinstance(server,ShortRecovery):
                    assert row['teacher_queries'] <= 8
                    row['assistance_events'] = list(server.events)
                common.episode_unit(run,'e2',key,row=row,arrays=arrays)
                rows[name].append(row)
                common.write_json(run/'heartbeat.json',{'status':'RUNNING','stage':'E2',
                    'model':name,'episodes_done':sum(len(value) for value in rows.values()),'episodes_planned':12,
                    'last_seed':entry['reset_seed'],'updated_utc':common.now_utc()})
                print(f"E2 {name} {entry['reset_seed']}: success={row['success']} teacher_queries={row['teacher_queries']}",flush=True)
        finally:
            if teacher is not None:
                teacher.close()
            if student is not None:
                student.teacher.close()
            if backend is not None:
                backend.close()
    payload = {'schema':'fte-E2-result-v1','status':'COMPLETE','rows':rows,
               'summary':rollout.summarize_paired(rows),'generated_utc':common.now_utc(),
               'scope':contract['interpretation'],'budget_spent_seconds':budget.state['spent_seconds']}
    common.write_json(run/'E2_RESULT.json',payload)
    return payload


def main(argv=None):
    args_list = list(sys.argv[1:] if argv is None else argv)
    if common.detach_entry('research.fte_followup.e2',args_list,DEFAULT_RUN):
        return 0
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',default=str(DEFAULT_RUN))
    parser.add_argument('--user-note',required=True)
    args = parser.parse_args(args_list)
    with common.worker_session(args.run,stage='plan-E2',device='cuda'):
        contract = freeze(args.run)
        budget = common.StageBudget(args.run,'E2',1.,bridge.digest(contract),args.user_note,'E2-evaluation')
        result = execute(args.run,contract,budget)
        print(result['status'],flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
