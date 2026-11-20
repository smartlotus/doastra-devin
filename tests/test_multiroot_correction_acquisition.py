from types import SimpleNamespace
from copy import deepcopy
import hashlib
import pytest
from test_multiroot_correction_rollouts import world,case_fixture
from research.multiroot_correction import acquisition,config
from research.control_induced_transfer import native_entry

def adapt_reset(monkeypatch,world,hash_for_root):
    b,s,initial,success,calls=world;current=[0]
    def reset(condition,root):
        current[0]=root;return initial(0)['window'][-1]
    b.reset=reset;b.ee=2;b.env.sign_body=1
    b.env.model.body=lambda name:SimpleNamespace(id=1)
    b.truth=lambda obs:acquisition.native.World(b).truth()
    monkeypatch.setattr(acquisition,'physical_initial_state',lambda backend:(hash_for_root(current[0]),{}))
    monkeypatch.setattr(acquisition.legacy_rollout,'_contact_flags',lambda *args:(False,False))
    monkeypatch.setattr(acquisition.native,'arrays',native_entry.arrays)
    monkeypatch.setattr(acquisition.native,'from_arrays',native_entry.from_arrays)
    s.close=lambda:None
    return b,s,success,calls

def test_sources_use3600_prefix_and_short_lookahead_without_refill(tmp_path,world,monkeypatch):
    b,s,success,calls=adapt_reset(monkeypatch,world,lambda root:hashlib.sha256(str(root).encode()).hexdigest())
    success[0]=73;c,l,_=case_fixture(tmp_path,'source',0,78)
    c.update(known_initial_hashes=[],training_root_ids={'6101':[1,2],'6102':[3,4]},source_cut=72,
        expert_attempts_per_source_seed=1,initial={str(seed):dict(run='unused',sha256='head') for seed in (6101,6102)})
    expected=[]
    def factory(c,folder,sha,steps,ledger):
        expected.append(steps);ledger.reserve(backends=1,encoder_loads=1);return s
    result=acquisition.collect_sources(c,l,backend_factory=lambda:(b,{'fixture':'CPU'}),student_factory=factory,release_backend=lambda b:None)
    assert expected==[3600,3600] and len(result['rows'])==4 and len(result['selected'])==2
    assert all(r['entry_available'] and r['lookahead_controls']==1 for r in result['rows'])
    assert l.state['used']['resets']==4 and l.state['actual_live_controls']==4*73
    assert l.state['used']['live_controls']==4*78
    used=deepcopy(l.state['used'])
    assert acquisition.collect_sources(c,l,backend_factory=lambda:pytest.fail('sealed source must skip'))==result
    assert l.state['used']==used
    l.close()

def test_pool_is_model_blind_and_excludes_known_and_internal_duplicates(tmp_path,world,monkeypatch):
    def hashes(root):return 'blocked' if root==100 else 'same_pair' if root in (101,102) else str(root)
    b,s,success,calls=adapt_reset(monkeypatch,world,hashes)
    c,l,_=case_fixture(tmp_path,'pool',0,1000)
    c.update(known_initial_hashes=['blocked'],training_root_ids={'6101':[],'6102':[]},development_probe_ids=list(range(100,122)))
    result=acquisition.development_pool(c,l,backend_factory=lambda:(b,{'fixture':'CPU'}),release_backend=lambda b:None)
    assert result['status']=='COMPLETE' and len(result['accepted'])==20 and len(result['rejected'])==2
    assert [r['root_seed'] for r in result['rejected']]==[100,102]
    assert not calls and l.state['used']['student_calls']==0 and l.state['used']['resets']==22
    l.close()
