"""Fixed-path workers; qualified original World is imported only for Native."""
from pathlib import Path
import hashlib
import json
import os
import time
import psutil

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'reports/20261020_p3a_minimal_json_producer_v1'


def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def raw_write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('x',encoding='utf8') as f:json.dump(value,f,indent=2);f.flush();os.fsync(f.fileno())


def case_path(case):
    if case not in ('normal','paused','unknown','packet_failure','commit_failure','native'):raise ValueError('fixed case only')
    return OUT/('native' if case=='native' else 'cpu')/case


def sources(expected=None):
    for rel,h in (read(OUT/'SOURCE_MANIFEST.json') if expected is None else expected).items():
        path=Path(rel) if Path(rel).is_absolute() else ROOT/rel
        if sha(path)!=h:raise ValueError('source drift:'+rel)


def load(case):
    macro=read(OUT/'CONTRACT.json')
    if max(time.time()-macro['start_wall'],time.monotonic()-macro['start_monotonic'])>=4500:raise RuntimeError('Frozen qualification expired; no restart')
    sources();run=case_path(case);c=read(run/'CONTRACT.json')
    if sha_json({k:v for k,v in c.items() if k!='digest'})!=c['digest']:raise ValueError('contract digest')
    if case=='native':
        if c['kind']!='TINY_NATIVE_MINIMAL_JSON' or read(OUT/'CPU_VERIFICATION.json')['status']!='PASS_CPU_PUBLIC_PRODUCER_CALLGRAPH':raise ValueError('Native not admitted')
        if c['cpu_verification_sha256']!=sha(OUT/'CPU_VERIFICATION.json'):raise ValueError('Native CPU gate drift')
    elif c['kind']!='CPU_ONLY_PRODUCTION_CALLGRAPH_FIXTURE' or [u['root'] for u in c['collection_units']]!=[-901,-902]:raise ValueError('CPU/science separation')
    return run,c


def sha_json(value):return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def worker(case,resume=False):
    # This accepted identity precedes numpy, simulator, collection or policy imports.
    run,c=load(case)
    stamp=run/('WORKER_RESUME_ACCEPTED.json' if resume else 'WORKER_ACCEPTED.json')
    raw_write(stamp,dict(pid=os.getpid(),created=psutil.Process().create_time(),case=case,contract_digest=c['digest'],real_native=case=='native'))
    from spatial.runtime import ProjectLock
    from . import evidence as io
    from .ledger import Ledger,Paused
    from .terminal import publish
    store=io.bind(run,c['output_cap_bytes']);store.fail_packet=c.get('fail_packet',False);store.fail_commit=c.get('fail_commit',False);store.crash_after_reserve=case=='unknown'
    if case=='native' and (store.fail_packet or store.fail_commit or store.crash_after_reserve):raise ValueError('Native test fault forbidden')
    with ProjectLock(run):
        b=Ledger(c,resume,run=run)
        if resume and (run/'STOP').exists():store.remove(run/'STOP')
        b.s['sessions']+=1;b.s['status']='RUNNING';b.persist()
        owner=dict(pid=os.getpid(),created=psutil.Process().create_time(),contract_digest=c['digest'],case=case)
        io.write(run/'owner.json',owner);store.event('worker',owner=owner,resume=resume)
        try:
            b.enter('collection')
            if case=='native':
                b.require_clean_pause()
                audit=dict(status='PASS_TINY_NATIVE_INTEGRATION',contract_digest=c['digest'],**verify_native(c,run)) if b.s.get('native_complete') else native_trial(c,b)
            else:
                from . import collection,audit as verifier
                from .fake import FakeWorld,paths
                collection.collect(c,b,world_factory=FakeWorld,path_provider=paths)
                b.enter('audit');audit=verifier.audit_collection(c,b,save_output=False)
            publish(run,c,b,audit)
        except BaseException as exc:
            b.s['status']='PAUSED' if isinstance(exc,Paused) else 'INCOMPLETE';b.s['error']=repr(exc);b.persist()
            io.write(run/('PAUSED.json' if isinstance(exc,Paused) else 'ERROR.json'),dict(error=repr(exc),pending=b.s['pending'],contract_digest=c['digest']),replace=True)
            if not isinstance(exc,Paused):raise
        finally:
            if (run/'owner.json').exists():store.remove(run/'owner.json')
            store.reconcile()
    # No required publication/budget tick after actual lease release.
    return b.s['status']


def native_trial(c,parent):
    import numpy as np
    from research.standard_reset_labeler.world import World
    from research.standard_reset_labeler.rules import replay_errors
    from .collection import CollectionBudget
    from . import evidence as io
    b=CollectionBudget(parent.run/'collection',c,parent);world=None
    try:
        parent.reserve('tiny-native-integration');b.begin_unit('new-technical-initial-state')
        world=World(c,b);initial=world.reset(c['technical_seed'],[0.,0.],kind='engineering_reset')
        packet=dict(seed=c['technical_seed'],delta=[0.,0.],integration=world.integration(world.live),model_body_pos=world.model.body_pos.copy())
        b.dump(b.run/'initial',dict(state=initial,pixels=world.images(),packet=packet))
        base=initial['mocap_xy'];actions=[np.asarray(base+[.001,0],np.float32),np.asarray(base+[.001,.001],np.float32)]
        live=[]
        for i,a in enumerate(actions):
            state=world.step(world.live,a,'live');pixels=world.images();b.dump(b.run/('live_'+str(i)),dict(state=state,action=a,pixels=pixels))
            b.commit(dict(live_controls=1,live_physics=50));live.append(state)
        live_bytes=world.live.__getstate__();model_bytes=world.model.__getstate__();rng=str(world.rng.bit_generator.state)
        b.begin_trial('two-control-native-copy',2);world.copy_live_to_trial()
        copied=world.record(world.trial);trial=[]
        for i,a in enumerate(actions):trial.append(world.step(world.trial,a,'trial'))
        b.dump(b.run/'trial',dict(origin=copied,states=trial,actions=actions));b.finish_trial()
        if world.live.__getstate__()!=live_bytes or world.model.__getstate__()!=model_bytes or str(world.rng.bit_generator.state)!=rng:raise ValueError('trial mutated live/model/RNG')
        world.restore_initial_trial(packet)
        for i,(a,expected) in enumerate(zip(actions,live)):
            state=world.step(world.trial,a,'replay');checks=replay_errors(expected,state)
            b.dump(b.run/('replay_'+str(i)),dict(state=state,action=a,checks=checks));b.commit(dict(replay_controls=1,replay_physics=50))
            if not all(v['passed'] for v in checks.values()):raise ValueError('native replay mismatch')
        b.persist('TINY_NATIVE_COMPLETE');parent.commit()
    finally:
        if world is not None:world.close()
        b.close()
    result=verify_native(c,parent.run)
    parent.s['native_complete']=True;parent.persist();parent.require_clean_pause()
    return dict(status='PASS_TINY_NATIVE_INTEGRATION',contract_digest=c['digest'],**result)


def verify_native(c,run):
    import numpy as np
    from research.matched_labeler.packet import load as packet_load
    from research.standard_reset_labeler.rules import replay_errors
    from .counter_audit import reconcile
    budget=read(run/'collection/NATIVE_BUDGET.json');tx=read(run/'collection/native_transactions/LEDGER.json')
    class AuditParent:pass
    partition=reconcile(c,run,budget,tx)
    initial,_=packet_load(run/'collection/initial');live=[]
    for i in range(2):
        a,_=packet_load(run/'collection'/('live_'+str(i)));b,_=packet_load(run/'collection'/('replay_'+str(i)))
        if not np.array_equal(a['action'],b['action']) or not all(v['passed'] for v in replay_errors(a['state'],b['state']).values()):raise ValueError('saved native parity')
        for image in a['pixels'].values():
            if image.shape!=(224,224,3) or image.dtype!=np.uint8 or float(image.std())<1:raise ValueError('native RGB')
        live.append(a['state'])
    trial,_=packet_load(run/'collection/trial')
    if not np.array_equal(trial['origin']['integration'],live[-1]['integration']):raise ValueError('saved copy parity')
    for kind in ('live','trial','replay'):
        if budget['used'][kind+'_controls']!=2 or budget['completed_physics'][kind]!=100 or budget['used'][kind+'_physics']!=100:raise ValueError('six-control native count')
    used=budget['used']
    if used['model_constructors']!=1 or used['data_constructors']!=2 or used['renderer_constructors']!=1 or used['engineering_reset']!=1 or used['replay_reset']!=1 or used['forward_calls']!=2 or used['renders']!=6:raise ValueError('native setup/observation count')
    if used['candidate_restores']+used['replay_initial_restores']!=2:raise ValueError('native restore count')
    return dict(actual=used,partition=partition,real_controls=6,real_physics=300,source='Saved actual World/native packets; no policy/teacher/student')
