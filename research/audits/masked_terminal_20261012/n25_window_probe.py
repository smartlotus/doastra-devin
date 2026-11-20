"""Inspect the exact two-frame cut window; no teacher query or relaxation."""
from copy import deepcopy
from research.skill_recovery import common
from research.rotation_reference import config,runner
from research.p1_closeout.runtime import Paused

def main():
    cfg=deepcopy(config.build());cfg.update(digest='n25-window-diagnostic-only',engineering_only=True,cap_hours=1/60)
    cfg['cells']=cfg['cells'][:1]
    run=common.ROOT/'.runtime/n25_two_frame_probe_20261012'
    if (run/'RESULT.json').exists():raise ValueError('retain completed diagnostic')
    error=None
    try:
        with common.worker_session(run,stage='N25 exact two-frame diagnostic',device='cuda'):runner.execute(cfg,run,prefix_only=True)
    except Paused as exc:
        error=str(exc)
    except ValueError as exc:
        error=str(exc)
    files=[str(p) for p in (run/'diagnostics').glob('*.json')]
    report={'status':'PASS' if (run/'PREFIX_ACCEPTANCE.json').exists() else 'CUT_INPUT_MISMATCH',
        'error':error,'diagnostic_files':files,'teacher_action_queries':0,'run':str(run)}
    common.write_json(run/'RESULT.json',report);print(report)
    for p in files:print(common.read_json(p))

if __name__=='__main__':main()
