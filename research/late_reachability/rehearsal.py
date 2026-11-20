"""Short native replay-pair validation with exact committed-episode resume."""
from copy import deepcopy
from . import config,evaluate
from research.skill_recovery import common,cycle_control
from research.p1_closeout.runtime import Paused

def main():
    cfg=deepcopy(config.load());cfg.update(selection=cfg['selection'][:1],max_steps=606,cap_hours=.1,max_teacher_calls=3,digest='n14-native-pair-rehearsal')
    run=common.ROOT/'.runtime/n14_pair_rehearsal_20261011'
    if common.owner_alive(run) or common.owner_alive(run/'evaluation'):raise ValueError('native rehearsal owner alive')
    key=f"{cfg['selection'][0]['seed']}|student"
    if common.episode_unit(run/'evaluation','evaluation',key) is None:
        with common.worker_session(run/'evaluation',stage='N14 isolated pair',device='cuda'):
            try:evaluate.execute(cfg,run/'evaluation',stop_after=1)
            except Paused:pass
            else:raise ValueError('rehearsal boundary stop failed')
    if not (run/'evaluation/STOP').exists():
        cycle_control.request_pause(run/'evaluation',note='isolated pause after committed unit')
    # A prior smoke attempt lacked a child owner. Reuse the actual project STOP check to acknowledge exit.
    try:
        with common.worker_session(run/'evaluation',stage='N14 native pause acknowledgment'):raise ValueError('STOP missing')
    except SystemExit as exc:
        if not str(exc).startswith('STOP present:'):raise
    cycle_control.resume(run/'evaluation',note='isolated N14 exact pair resume')
    with common.worker_session(run/'evaluation',stage='N14 isolated pair resume',device='cuda'):
        result=evaluate.execute(cfg,run/'evaluation')
    if result['episodes']!=2 or result['teacher_query_ledger']['attempted_calls']!=1:raise ValueError('native resume repeated committed episode')
    common.write_json(common.ROOT/'reports/late_reachability_20261011/NATIVE_REHEARSAL.json',{'status':'PASS','scope':'two606-step episodes, one600-step prefix pair and one teacher query; engineering only',
        'late_hashes':[r['late_state_sha256'] for r in result['rows']],'camera_pairs':[r['late_camera_sha256'] for r in result['rows']],
        'teacher_calls':1,'budget':common.read_json(run/'evaluation/budget_ledger.json')})
    print('N14 native paired prefix and committed-unit resume PASS')

if __name__=='__main__':main()
