"""Isolated, bounded native camera/query/pause smoke; never a competence result."""
from copy import deepcopy
from pathlib import Path
from . import config,evaluate,control
from research.skill_recovery import common,cycle_control
from research.p1_closeout.runtime import Paused

def main():
    control._set_runtime_env()
    run=common.ROOT/'.runtime/n13_native_rehearsal_20261011'
    if run.exists():raise ValueError('rehearsal already exists; preserve evidence')
    cfg=deepcopy(config.load());cfg.update(selection=cfg['selection'][:1],max_steps=12,cap_hours=.1,query_cap=4,queries_per_episode=2,digest='n13-isolated-native-rehearsal')
    class PauseTeacher(evaluate.RawTeacher):
        def raw(self,window):
            out=super().raw(window)
            cycle_control.request_pause(run,note='isolated native smoke after teacher query')
            return out
    with common.worker_session(run,stage='isolated N13 pause rehearsal',device='cuda'):
        try:evaluate.execute(cfg,run/'relabel',teacher_factory=PauseTeacher)
        except Paused:pass
        else:raise ValueError('pause did not occur')
    ledger_before=common.read_json(run/'relabel/teacher_query_ledger.json')
    orphan=run/'relabel/queries/attempt_0001.npz';orphan_sha=common.sha256_file(orphan)
    cycle_control.resume(run,note='isolated native smoke exact resume')
    cycle_control.resume(run/'relabel',note='isolated native smoke exact resume')
    with common.worker_session(run,stage='isolated N13 resume rehearsal',device='cuda'):
        result=evaluate.execute(cfg,run/'relabel')
    if result['episodes']!=1 or result['teacher_query_ledger']['attempted_calls']!=3 or common.sha256_file(orphan)!=orphan_sha:raise ValueError('replay/ledger failure')
    report={'status':'PASS','scope':'one native 12-step episode with mid-query STOP and replay; not scientific capability',
        'attempts_before':ledger_before['attempted_calls'],'attempts_after':3,'orphan_sha256':orphan_sha,
        'provenance':result['rows'][0]['provenance'],'budget':common.read_json(run/'relabel/budget_ledger.json')}
    common.write_json(common.ROOT/'reports/in_situ_relabel_20261011/NATIVE_REHEARSAL.json',report)
    print(report)

if __name__=='__main__':main()
