"""Execute only the newly authorized plan section 5.D, preserving the B/C cycle."""
from __future__ import annotations
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]
from research.skill_recovery import common, cycle_control
from research.fte_followup.cycle import Cycle, BRIDGE_RUN, LABEL_RUN, CORRECTION_RUN

DEFAULT_RUN = ROOT / 'runs/fte_followup_d_20261008'


def run_d(cycle):
    declaration = {
        'schema': 'fte-plan-D-authorization-v1', 'plan_section': '5.D',
        'source_student': str(BRIDGE_RUN), 'selection': 'original chronological FTE seed6101 baseline; no best-seed selection',
        'authorization': cycle.note, 'episodes_max': 12, 'queries_per_episode_max': 8,
        'queries_max': 96, 'extra_updates_per_arm': 1000, 'batch': 64,
        'correction_fraction': .5, 'stage_caps_hours': {'queries': 1., 'features': .25,
                                  'matched_training': 1., 'development_evaluation': 1.},
        'max_D_active_hours': 3.25, 'registered_cycle_ceiling_hours': 12,
        'outside_plan_actions': []}
    path = cycle.run_dir / 'D_EXECUTION_CONTRACT.json'
    if path.exists():
        previous = common.read_json(path)
        for key in declaration:
            if key != 'authorization' and declaration[key] != previous[key]:
                raise ValueError('D execution contract drift')
    else:
        common.write_json(path, declaration)
    cycle.state['branch'] = 'STUDENT_STATE_CORRECTION'
    cycle.save()
    if not cycle.stage('in_situ_queries', 'research.skill_recovery.relabel',
        ['collect','--student','fte6','--fte6-run',BRIDGE_RUN,'--run',LABEL_RUN,
         '--cap-hours',1,'--user-note',cycle.note],LABEL_RUN,LABEL_RUN/'RELABEL_RECEIPT.json'):
        return
    receipt = common.read_json(LABEL_RUN/'RELABEL_RECEIPT.json')
    if receipt['label_valid_queries'] == 0:
        cycle.state['status'] = 'D_CLOSED_NO_VALID_LABELS'
        cycle.save()
        return
    for action, cap, receipt_path in [('cache',.25,'CORRECTION_FEATURES.npz'),
                                    ('train',1,'student_state_correction/RESULT_CORRECTION.json')]:
        if not cycle.stage('correction_'+action, 'research.fte_followup.correction',
            [action,'--run',CORRECTION_RUN,'--cap-hours',cap,'--user-note',cycle.note],
            CORRECTION_RUN,CORRECTION_RUN/receipt_path):
            return
    if not cycle.correction_eval():
        return
    cycle.state['status'] = 'D_PLAN_FLOW_COMPLETE'
    cycle.save()


def main(argv=None):
    args_list = list(sys.argv[1:] if argv is None else argv)
    if common.detach_entry('research.fte_followup.d_cycle', args_list, DEFAULT_RUN):
        return 0
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=['run','resume'])
    parser.add_argument('--run',default=str(DEFAULT_RUN))
    parser.add_argument('--user-note',required=True)
    args = parser.parse_args(args_list)
    if args.command == 'resume':
        state = common.read_json(Path(args.run)/'FOLLOWUP_STATE.json')
        if common.owner_alive(args.run):
            raise SystemExit('D owner still alive')
        for record in state['stages'].values():
            if record['status'] == 'PAUSED':
                cycle_control.resume(Path(record['run']), note=args.user_note)
        cycle_control.resume(Path(args.run),note=args.user_note)
    with common.worker_session(args.run,stage='plan-D'):
        cycle = Cycle(args.run,args.user_note)
        run_d(cycle)
        print(cycle.state['status'],flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
