from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
from research.teacher_stability import config,runner
from research.skill_recovery import common
from research.p1_closeout.runtime import Paused

def fixture(tmp_path,monkeypatch):
    image=np.arange(768,dtype=np.uint8).reshape(16,16,3);raw=np.arange(32,dtype=np.float32).reshape(16,2)/1000
    window={'cam_top':np.stack([image,image]),'cam_side':np.stack([image,image]),'joint_state':np.zeros((2,5),dtype=np.float32),'teacher_raw_chunk':raw}
    path=tmp_path/'archive.npz';common.atomic_npz(path,**window)
    cfg={'digest':'n16-engineering-fixture','source_run':'not-read','source_key':'fixture','windows':[{'step':618,'path':str(path),'teacher_seed':9}],
        'repetitions_per_archived_window':2,'replay_instances':3,'max_teacher_calls':9,'cap_hours':1,'scope':'fixture',
        'reading_rules':{s:s for s in ('fixed_input_inference_variability','fixed_input_historical_shift','rendering_input_sensitivity','rendering_variation_without_output_change','not_reproduced_on_fixed_bank')}}
    original=common.episode_unit
    def unit(run,stage,key,**kw):
        if str(run)=='not-read':return {},{}
        return original(run,stage,key,**kw)
    monkeypatch.setattr(common,'episode_unit',unit)
    calls=[]
    class Teacher:
        def __init__(self,*_):self.server=SimpleNamespace(backend=None,chunk=self.chunk)
        def chunk(self,frames,seed):calls.append(seed);return raw.copy()
    def capture(cfg,run,index,source,backend_factory):
        saved=original(run,'rendering',f'render_{index}')
        if saved:return saved
        row={'instance':index,'physical_sha256':'same-live-state','camera_hashes':runner.camera_hashes(window)}
        original(run,'rendering',f'render_{index}',row=row,arrays=window)
        return row,window
    monkeypatch.setattr(runner,'capture',capture)
    return cfg,Teacher,calls,window

def test_atomic_duplicate_pairs_resume_without_requerying_complete_pair(tmp_path,monkeypatch):
    cfg,Teacher,calls,_=fixture(tmp_path,monkeypatch)
    with pytest.raises(Paused):runner.execute(cfg,tmp_path/'run',teacher_factory=Teacher,pause_after=2)
    assert len(calls)==2
    result=runner.execute(cfg,tmp_path/'run',teacher_factory=Teacher)
    assert len(calls)==5 and result['teacher_query_ledger']['attempted_calls']==5
    assert result['reading']['reading']=='not_reproduced_on_fixed_bank'
    def refuse(*_):raise AssertionError('complete forwards should not reload teacher')
    runner.execute(cfg,tmp_path/'run',teacher_factory=refuse)
    assert len(calls)==5

def test_partial_pair_failure_retains_attempts_and_recomputes_pair_in_one_process(tmp_path,monkeypatch):
    cfg,Teacher,calls,_=fixture(tmp_path,monkeypatch)
    class Failure(Teacher):
        def chunk(self,frames,seed):
            if len(calls)==1:raise RuntimeError('injected partial pair failure')
            return super().chunk(frames,seed)
    with pytest.raises(RuntimeError):runner.execute(cfg,tmp_path/'run',teacher_factory=Failure)
    assert common.read_json(tmp_path/'run/teacher_query_ledger.json')['attempted_calls']==2
    assert common.episode_unit(tmp_path/'run','pairs','618') is None
    result=runner.execute(cfg,tmp_path/'run',teacher_factory=Teacher)
    assert result['teacher_query_ledger']['attempted_calls']==7
    assert len(list((tmp_path/'run/units/forwards').glob('*.json')))==6

def test_reading_keeps_inference_and_rendering_dimensions_separate():
    names=['fixed_input_inference_variability','fixed_input_historical_shift','rendering_input_sensitivity','rendering_variation_without_output_change','not_reproduced_on_fixed_bank']
    cfg={'reading_rules':{s:s for s in names}}
    inputs=[(False,True,True,True),(True,False,True,True),(True,True,True,True),(True,True,True,False),(True,True,False,False)]
    assert [config.decide(cfg,*x)['reading'] for x in inputs]==names

def test_same_pixel_buffer_and_controlled_one_value_perturbation_have_distinct_hashes():
    a=np.arange(768,dtype=np.uint8).reshape(16,16,3);b=a.copy();b[0,0,0]+=1
    assert runner.array_hash(a)==runner.array_hash(a.copy())
    assert runner.array_hash(a)!=runner.array_hash(b)
    raw=np.arange(32,dtype=np.float32).reshape(16,2);changed=raw.copy();changed[12,0]+=1
    report=runner.comparison(raw,changed)
    assert not report['raw16_exact'] and report['served_exact'] and report['max_served_abs_error_m']==0
