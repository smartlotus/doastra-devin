"""C004 webpage findings reproduced with pinned V2 code and fake-world fault boundaries."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import importlib.util,json
import numpy as np
import pytest
from research.skill_recovery import common
from research.multiroot_correction import config,codec,control,data,rollouts,expert,storage
from research.multiroot_correction.runtime import Ledger,Paused,UnknownWork
from test_multiroot_correction_rollouts import world,case_fixture
from test_multiroot_correction_codec import cfg

class HardCrash(BaseException):pass

def evidence(path,**values):common.write_json(path/'C004R_CASE_EVIDENCE.json',values)

def test_reviewed_v2_lazy_anchor_fault_occurs_after_real_fixture_actions(tmp_path,world,monkeypatch):
    source=config.PLAN/'source_snapshot_v2/research/multiroot_correction/codec.py'
    old=common.read_json(config.PLAN/'CONTRACT_PREPARED_V2.json')
    assert common.sha256_file(source)==old['sources']['research/multiroot_correction/codec.py']
    spec=importlib.util.spec_from_file_location('_reviewed_c004_codec',source);reviewed=importlib.util.module_from_spec(spec);spec.loader.exec_module(reviewed)
    b,s,initial,success,calls=world;run=tmp_path/'run';c,l,case=case_fixture(run,'source',0,78)
    bound,_=cfg(tmp_path,monkeypatch,prepare=False);c.update(storage=bound['storage'],inputs=bound['inputs'])
    old_arrays=rollouts.native_entry.arrays
    monkeypatch.setattr(rollouts.native_entry,'arrays',lambda p:dict(old_arrays(p),native_data_bytes=np.full(8192,p['current_step'],np.uint8)))
    monkeypatch.setattr(data.codec,'pack',reviewed.pack)
    atomic=common.atomic_npz
    def fail_anchor(path,**arrays):
        if Path(path).parent.name=='native_anchor':raise OSError('reviewed V2 anchor NPZ fixture fault')
        return atomic(path,**arrays)
    monkeypatch.setattr(common,'atomic_npz',fail_anchor)
    with pytest.raises(OSError):rollouts.run(c,l,case,initial(0),b,lambda:s,fresh=True)
    assert b.env.current_step==6 and calls==[0] and l.state['pending_live'] is not None
    with pytest.raises(UnknownWork):l.reconcile()
    evidence(tmp_path,finding='F1',version='pinned_V2',physics_controls=6,student_forwards=1,pending_live=True,recovery='UNKNOWN_WORK_NO_REPLAY')
    l.close()


@pytest.mark.parametrize('failure',['npz','receipt'])
def test_anchor_failure_precedes_manifest_dispatch_and_same_frozen_launch_can_retry(tmp_path,monkeypatch,failure):
    c,raw=cfg(tmp_path,monkeypatch,prepare=False);run=tmp_path/'run'
    c.update(run='run',authorization_source='fixture_standing_authority',storage_planning=dict(estimated_required_free_bytes=0))
    frozen=tmp_path/'FROZEN.json';calls=[];fault=[True];freezes=[]
    monkeypatch.setattr(config,'ROOT',tmp_path);monkeypatch.setattr(config,'RUN',run);monkeypatch.setattr(config,'FROZEN',frozen)
    monkeypatch.setattr(config,'validate',lambda c,execution=False:c);monkeypatch.setattr(config,'load',lambda execution=False:c)
    monkeypatch.setattr(common,'runtime_source_identity',lambda:{})
    def freeze(path):freezes.append(path);common.write_json(frozen,dict(digest=c['digest']))
    monkeypatch.setattr(config,'freeze',freeze)
    actual_dispatch=control.dispatch
    def launch(c,action):return actual_dispatch(c,action,run=run,launcher=lambda p:(calls.append(str(p)) or dict(pid=99999999,created=1.)))
    monkeypatch.setattr(control,'dispatch',launch)
    atomic=common.atomic_npz;write=common.write_json
    def npz(path,**arrays):
        if fault[0] and failure=='npz' and Path(path).parent.name=='native_anchor':raise OSError('F1 injected anchor NPZ failure')
        return atomic(path,**arrays)
    def receipt(path,row):
        if fault[0] and failure=='receipt' and Path(path).parent.name=='native_anchor':raise OSError('F1 injected anchor receipt failure')
        return write(path,row)
    monkeypatch.setattr(common,'atomic_npz',npz);monkeypatch.setattr(common,'write_json',receipt)
    with pytest.raises(OSError):control.main(['launch','--decision','C005_fixture.md'])
    assert frozen.exists() and not (run/'MANIFEST.json').exists() and not (run/'PIPELINE_STATE.json').exists()
    assert not (run/'budget_ledger.json').exists() and not calls
    before=common.sha256_file(frozen);fault[0]=False
    # The original launch entry reuses the frozen contract: omit --decision, never delete locks/contracts.
    control.main(['launch'])
    assert len(calls)==len(freezes)==1 and common.sha256_file(frozen)==before
    assert common.read_json(run/'MANIFEST.json')['contract_digest']==c['digest']
    assert not (run/'budget_ledger.json').exists()
    evidence(tmp_path,finding='F1',fault=failure,physics_controls=0,model_forwards=0,pending_live=False,
        manifest_before_failure=False,frozen_contract_retained=True,reentry='launch without --decision',frozen_sha_unchanged=True,dispatches_after_repair=1)


def test_pack_no_longer_lazily_publishes_anchor(tmp_path,monkeypatch):
    c,raw=cfg(tmp_path,monkeypatch,prepare=False)
    with pytest.raises(ValueError,match='receipt missing'):codec.pack(tmp_path/'run',c,dict(native_data_bytes=raw))
    assert not (tmp_path/'run/native_anchor').exists()


def test_worker_refuses_missing_published_anchor_before_ledger_and_stages(tmp_path,monkeypatch):
    from contextlib import nullcontext
    from research.multiroot_correction import campaign
    c,raw=cfg(tmp_path,monkeypatch,prepare=False);c['run']='run';run=tmp_path/'run'
    common.write_json(run/'MANIFEST.json',dict(task='multiroot-corrective-calibration',contract_digest=c['digest']))
    monkeypatch.setattr(config,'ROOT',tmp_path);monkeypatch.setattr(config,'validate',lambda c,execution=False:c)
    monkeypatch.setattr(common,'worker_session',lambda *a,**k:nullcontext())
    monkeypatch.setattr(campaign,'stages',lambda *a:pytest.fail('missing worker anchor must not enter any scientific stage'))
    with pytest.raises(ValueError,match='receipt missing'):campaign.execute(c)
    assert not (run/'budget_ledger.json').exists()
    evidence(tmp_path,finding='F1',component='worker_precondition',physics_controls=0,model_forwards=0,pending_live=False,
        reading='MISSING_PUBLISHED_ANCHOR_REFUSED_BEFORE_LEDGER_AND_STAGES')


def expert_case(tmp_path,world,monkeypatch,hit=84):
    b,student,initial,success,calls=world;success[0]=hit;run=tmp_path/'run'
    c,parent,_=case_fixture(run,'expert',0,78)
    c.update(expert={},run='unused',parity_atol=1e-10,truth_atol=1e-8,scope='isolated fake-world finding fixture')
    case=dict(key='6101|visit|1',cut_step=72,source_seed=6101,root_seed=1)
    packet=initial(72)
    monkeypatch.setattr(expert.native,'arrays',rollouts.native_entry.arrays)
    monkeypatch.setattr(expert.native,'from_arrays',rollouts.native_entry.from_arrays)
    monkeypatch.setattr(expert.native,'restore',rollouts.native_entry.restore)
    monkeypatch.setattr(expert,'integration',rollouts.integration)
    monkeypatch.setattr(expert,'progress',lambda *a,**k:None)
    common.episode_unit(run,'cuts',case['key'],row=dict(contract_digest='fixture'),arrays=expert.native.arrays(packet))
    w=SimpleNamespace(backend=b,env=b.env,truth=rollouts.native.World(b).truth);path=np.full((6,2),.15,np.float32)
    for sweep,start in enumerate((72,78)):
        b.env.current_step=start;states=[w.truth()];integrations=[rollouts.integration(b)]
        for action in path:b.env.step(action);states.append(w.truth());integrations.append(rollouts.integration(b))
        key=case['key']+f'|sweep|{sweep}|0'
        common.episode_unit(run,'trials',key,row=dict(status='COMPLETE',contract_digest='fixture',case_key=case['key'],step=start),
            arrays=expert.storage.trace_arrays(states,integrations,path))
    b.env.current_step=72
    def select(run,c,case,w,history,state,ledger,show):
        state.update(phase='live',selected_trial=case['key']+f"|sweep|{state['sweep']}|0",path_offset=0)
    def qualify(run,c,case,*rest):common.episode_unit(run,'qualification',case['key'],row=dict(contract_digest='fixture'),arrays={})
    monkeypatch.setattr(expert.search,'select',select);monkeypatch.setattr(expert,'qualify',qualify)
    detail=expert.SpecialistLedger(run,expert.specialist_config(c,[case]),parent);detail.activate(case['key'])
    executed=[];actual_step=b.env.step
    def step(action):result=actual_step(action);executed.append(b.env.current_step);return result
    b.env.step=step
    return c,parent,detail,case,w,executed


@pytest.mark.parametrize('point',['after_actions','after_checkpoint','after_rgb','before_case','after_case'])
def test_expert_hard_windows_recover_committed_rgb_or_preserve_unknown(tmp_path,world,monkeypatch,point):
    hit=84 if point in ('after_checkpoint','after_rgb') else 78
    c,parent,detail,case,w,executed=expert_case(tmp_path,world,monkeypatch,hit);run=parent.run;fault=[True]
    if point=='after_actions':
        original=expert.camera_stats
        def camera(*args,**kwargs):
            if fault[0] and w.env.current_step==78:fault[0]=False;raise HardCrash('after actions before persistence')
            return original(*args,**kwargs)
        monkeypatch.setattr(expert,'camera_stats',camera)
    elif point=='after_checkpoint':
        original=expert.persist
        def persist(*args,**kwargs):
            result=original(*args,**kwargs)
            if fault[0] and w.env.current_step==78:fault[0]=False;raise HardCrash('after advanced checkpoint before RGB receipt')
            return result
        monkeypatch.setattr(expert,'persist',persist)
    elif point=='after_rgb':
        original=data.expert_chunk
        def rgb(*args,**kwargs):
            result=original(*args,**kwargs)
            if fault[0]:fault[0]=False;raise HardCrash('after RGB receipt before parent ledger commit')
            return result
        monkeypatch.setattr(data,'expert_chunk',rgb)
    else:
        original=expert.finish_case
        def finish(*args,**kwargs):
            if point=='before_case' and fault[0]:fault[0]=False;raise HardCrash('before case publication')
            result=original(*args,**kwargs)
            if fault[0]:fault[0]=False;raise HardCrash('after case publication before RGB receipt')
            return result
        monkeypatch.setattr(expert,'finish_case',finish)
    with pytest.raises(HardCrash):expert.continue_case(run,detail.c,case,w,detail)
    assert executed==list(range(73,79)) and parent.state['used']['live_controls']==6
    committed_rgb=common.episode_unit(run,'expert_chunks',case['key']+'|live|72') is not None
    published=common.episode_unit(run,'cases',case['key'])
    checkpoint=expert.storage.load_checkpoint(run,detail.c,case)
    checkpoint_step=checkpoint[1]['current_step']
    detail.close();parent.close();restarted=Ledger(run,c)
    if point!='after_rgb':
        with pytest.raises(UnknownWork):restarted.reconcile()
        assert restarted.state['used']['live_controls']==6 and restarted.state['actual_live_controls']==0
        assert len(executed)==6 and not committed_rgb
        if published:
            with pytest.raises(ValueError,match='synchronized expert block absent'):expert.qualified_fragment(run,detail.c,case,published[0])
        reading='UNKNOWN_WORK_NO_REPLAY_NO_QUALIFIED_SUCCESS'
    else:
        restarted.reconcile();restarted.reconcile()
        assert restarted.state['actual_live_controls']==6 and checkpoint_step==78
        next_detail=expert.SpecialistLedger(run,detail.c,restarted);next_detail.activate(case['key'])
        row=expert.continue_case(run,next_detail.c,case,w,next_detail)
        assert row['controls']==12 and executed==list(range(73,85))
        assert expert.qualified_fragment(run,next_detail.c,case,row)['executed_h6_labels_valid']
        assert restarted.state['actual_live_controls']==restarted.state['used']['live_controls']==12
        next_detail.close();reading='COMMITTED_RGB_RECONCILED_ONCE_AND_CONTINUED_NO_REPLAY'
    evidence(tmp_path,finding='F2',interruption=point,executed_controls=len(executed),checkpoint_step=checkpoint_step,
        RGB_receipt_at_interruption=committed_rgb,case_published_at_interruption=published is not None,reading=reading)
    restarted.close()


@pytest.mark.parametrize('pause',['STOP','STORAGE_SAFETY'])
def test_expert_normal_pause_after_block_has_rgb_checkpoint_and_exact_resume(tmp_path,world,monkeypatch,pause):
    c,parent,detail,case,w,executed=expert_case(tmp_path,world,monkeypatch,84);run=parent.run
    if pause=='STOP':
        actual_step=w.env.step
        def step(action):
            result=actual_step(action)
            if w.env.current_step==75:(run/'STOP').write_text('isolated explicit fixture pause')
            return result
        w.env.step=step;exception=Paused
    else:
        from research.multiroot_correction import runtime
        original=runtime.check_space;first=[True]
        def check(*args,**kwargs):
            if first[0] and w.env.current_step>=78:first[0]=False;raise storage.StorageLow('isolated disk-safety boundary')
            return original(*args,**kwargs)
        monkeypatch.setattr(runtime,'check_space',check);exception=storage.StorageLow
    with pytest.raises(exception):expert.continue_case(run,detail.c,case,w,detail)
    assert executed==list(range(73,79)) and parent.state['pending_live'] is None
    assert common.episode_unit(run,'expert_chunks',case['key']+'|live|72') is not None
    assert expert.storage.load_checkpoint(run,detail.c,case)[1]['current_step']==78
    detail.close();parent.close()
    if pause=='STOP':(run/'STOP').unlink()
    resumed=Ledger(run,c);resumed.reconcile();next_detail=expert.SpecialistLedger(run,detail.c,resumed);next_detail.activate(case['key'])
    row=expert.continue_case(run,next_detail.c,case,w,next_detail)
    assert executed==list(range(73,85)) and resumed.state['actual_live_controls']==resumed.state['used']['live_controls']==12
    assert expert.qualified_fragment(run,next_detail.c,case,row)['synchronized_rgb_valid']
    evidence(tmp_path,finding='F2',normal_pause=pause,committed_first_block=6,checkpoint_step=78,pending_at_pause=False,
        total_controls=12,reading='SAFE_PAUSE_RESUME_WITHOUT_DUPLICATION')
    next_detail.close();resumed.close()
