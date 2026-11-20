from types import SimpleNamespace
import copy
import numpy as np
import pytest
from research.feedback_cycle import config,worker
from research.skill_recovery import rollout,common
from research.p1_closeout.contract import digest


def test_real_h1_uses_fresh_observation_after_every_action(monkeypatch):
    class Backend:
        def __init__(self):
            self.env=self;self.model=SimpleNamespace(body=lambda _:SimpleNamespace(id=1));self.ee=2
            self.device=SimpleNamespace(type='cpu');self.torch=SimpleNamespace(manual_seed=lambda _:None,cuda=SimpleNamespace(is_available=lambda:False))
        def reset(self,*args):self.tick=0;return {'tick':0}
        def step(self,action):self.tick+=1;return {'tick':self.tick},0,self.tick==6,False,{}
        def truth(self,obs):
            done=obs['tick']==6
            return {'dxy':.01 if done else .1,'yaw_error_deg':0 if done else 8,
                    'block_yaw':0 if done else .14,'target_yaw':0,'block_xy':np.zeros(2),
                    'target_xy':np.ones(2)*.1,'ee_xy':np.zeros(2),'joint_state':np.zeros(5)}
    class Server:
        def __init__(self):self.seen=[]
        def synchronize(self):pass
        def chunk(self,window):self.seen.append([w['tick'] for w in window]);return np.zeros((6,2))
    monkeypatch.setattr(rollout,'_contact_flags',lambda *_:[False])
    a=Server();b=Server()
    row6,_=rollout.trajectory(Backend(),a,condition={'id':'home'},reset_seed=1,inference_seed=2,mode='h6',horizon=6)
    row1,_=rollout.trajectory(Backend(),b,condition={'id':'home'},reset_seed=1,inference_seed=2,mode='h1',horizon=6)
    assert row6['steps']==row1['steps']==6 and row6['success'] and row1['success']
    assert a.seen==[[0,0]]
    assert b.seen==[[0,0],[0,1],[1,2],[2,3],[3,4],[4,5]]
    assert row1['generations']==6 and row6['generations']==1


def test_late_reset_binding_is_not_fabricated_or_mutated():
    cfg={'digest':'root','diagnostic':{'reset_payload':{'old':True},'states':20,'arms':list(config.ARMS)},
         'revalidation':{'budget_per_model_hours':1.}}
    payload={'base_seed':config.BASE,'resets':[{'seed':config.BASE+k,'initial_state_sha256':str(k)} for k in range(20)]}
    bound=config.effective_cfg(cfg,payload);job=config.model_cfg(bound,6101)
    assert cfg['diagnostic']['reset_payload']=={'old':True}
    assert len(job['diagnostic']['registered_initial_hashes'])==20 and job['diagnostic']['episodes']==120
    assert job['digest']==digest({k:v for k,v in job.items() if k!='digest'})
    with pytest.raises(ValueError):config.effective_cfg(cfg,{'base_seed':0,'resets':payload['resets']})


def test_noise_average_uses_h6_only_and_never_selects_best_draw(tmp_path):
    cfg={'digest':'fixture','diagnostic':{'train_seeds':[6101],'arms':list(config.ARMS),'states':4,
         'registered_initial_hashes':{str(k):str(k) for k in range(4)}}}
    wins={'baseline_h6':0,'baseline_h1':4,'noise_a':4,'anti_a':0,'noise_b':2,'anti_b':2}
    rows={}
    for arm in config.ARMS:
        values=[]
        for k in range(4):
            row={'reset_seed':k,'success':k<wins[arm],'valid':True,'stage':'complete' if k<wins[arm] else 'rotation_completion',
                 'contract_digest':'fixture','initial_state_sha256':str(k),'generations':2,'wall_s':1.}
            common.episode_unit(tmp_path,'diagnostic',f'6101|{arm}|{k}',row=row,arrays={'test':np.zeros(1)})
            values.append(row)
        rows[f'6101|{arm}']=values
    result=worker.finish(cfg,tmp_path,rows)['models']['6101']
    assert result['feedback_h1_minus_h6']['difference_pp']==100
    assert result['noise_mean_minus_h6']['difference_pp']==50
    assert result['noise_mean_minus_h6']['reset_clusters']==4
    assert result['instrumented_cost']['baseline_h1']['scope'].startswith('instrumented')


def test_finish_refuses_missing_or_drifted_committed_evidence(tmp_path):
    cfg={'digest':'fixture','diagnostic':{'train_seeds':[6101],'arms':list(config.ARMS),'states':1,
         'registered_initial_hashes':{'1':'same'}}}
    rows={f'6101|{a}':[{'reset_seed':1,'valid':True,'success':False}] for a in config.ARMS}
    with pytest.raises(ValueError,match='receipt'):worker.finish(cfg,tmp_path,rows)


def test_fresh_worker_adapter_commits_new_pool_and_h1_telemetry(tmp_path,monkeypatch):
    import spatial.backend
    from research.g2_revalidation import worker as observed
    from research.g2_diagnostic import runner
    monkeypatch.setattr(config,'RUN',tmp_path)
    class Backend:
        def __init__(self,*args):
            self.env=self;self.model=SimpleNamespace(body=lambda _:SimpleNamespace(id=1));self.ee=2
            self.device=SimpleNamespace(type='cpu')
            self.torch=SimpleNamespace(manual_seed=lambda _:None,cuda=SimpleNamespace(is_available=lambda:False,manual_seed_all=lambda _:None))
        def reset(self,condition,seed):self.tick=0;self.last_seed=seed;return self.obs()
        def obs(self):
            image=np.arange(192,dtype='uint8').reshape(8,8,3)
            return {'tick':self.tick,'cam_top':image,'cam_side':image.copy()}
        def step(self,action):self.tick+=1;return self.obs(),0,self.tick==2,False,{}
        def truth(self,obs):
            done=obs['tick']==2
            return {'dxy':.01 if done else .1,'yaw_error_deg':0 if done else 8,'block_yaw':0 if done else .14,
                    'target_yaw':0,'block_xy':np.zeros(2),'target_xy':np.ones(2)*.1,'ee_xy':np.zeros(2),'joint_state':np.zeros(5)}
        def close(self):pass
    class Server:
        def __init__(self):self.teacher=SimpleNamespace(conditioning=lambda _:np.ones(2,dtype='float32'))
        def chunk(self,window):self.teacher.conditioning(window);return np.zeros((6,2),dtype='float32')
        def synchronize(self):pass
        def close(self):pass
    monkeypatch.setattr(spatial.backend,'RealBackend',Backend)
    monkeypatch.setattr(observed,'ResetGuard',lambda b,_:b)
    monkeypatch.setattr(runner,'ResetGuard',lambda b,_:b)
    monkeypatch.setattr(observed.long_term,'fte_server',lambda *_:Server())
    monkeypatch.setattr(worker,'physical_initial_state',lambda b:(str(b.last_seed),{}))
    monkeypatch.setattr(rollout,'_contact_flags',lambda *_:[False])
    monkeypatch.setattr(rollout,'materialize_dev_resets',lambda backend,**kw:{'base_seed':config.BASE,
                         'resets':[{'seed':config.BASE+k} for k in range(20)]})
    preflight={'resets':[{'seed':k,'initial_state_sha256':str(k)} for k in range(20)]}
    cfg={'digest':'fixture','runtime_sources':{'fixture':'fixed'},'diagnostic':{'train_seeds':[6101,6102],
         'states':20,'arms':list(config.ARMS),'reset_payload':preflight,'rms_mm':2.,'noise_streams':{'a':91001,'b':91002}},
         'revalidation':{'budget_per_model_hours':1.,'rgb_min_dynamic_range':2,'initial_action_tolerance_mm':.1,
                         'golden_actions':{'6101':{str(k):[0,0] for k in range(20)}}}}
    original_observed_config=observed.config
    result=worker.execute(cfg,tmp_path/'model_6101',6101)
    assert observed.config is original_observed_config
    assert result['status']=='COMPLETE' and result['total_episodes']==120
    assert common.read_json(tmp_path/'RESETS_MATERIALIZED.json')['base_seed']==config.BASE
    fresh=common.episode_unit(tmp_path/'model_6101','diagnostic',f'6101|baseline_h1|{config.BASE}')
    six=common.episode_unit(tmp_path/'model_6101','diagnostic',f'6101|baseline_h6|{config.BASE}')
    assert fresh[0]['mode']=='h1' and fresh[0]['generations']==2 and len(fresh[1]['conditioning_norm'])==2
    assert six[0]['mode']=='h6' and six[0]['generations']==1
    assert all(common.read_json(p)['row']['reset_seed']>=config.BASE for p in (tmp_path/'model_6101/units/diagnostic').glob('*.json'))


def fixture_contract():
    """A contract carrying the preflight payload plus a freshly materialized payload that differs."""
    stale={'base_seed':20274001,'resets':[{'seed':20274002+k,'initial_state_sha256':'stale%d'%k} for k in range(20)]}
    fresh={'base_seed':config.BASE,'resets':[{'seed':config.BASE+k,'initial_state_sha256':'fresh%d'%k} for k in range(20)]}
    cfg={'digest':'root','diagnostic':{'train_seeds':[6101,6102],'arms':list(config.ARMS),'states':20,
         'reset_payload':stale},'revalidation':{'budget_per_model_hours':1.}}
    cfg['digest']=digest({k:v for k,v in cfg.items() if k!='digest'})
    return cfg,fresh


def test_verify_child_follows_materialized_resets_not_the_preflight_payload(tmp_path,monkeypatch):
    from research.feedback_cycle import control
    cfg,fresh=fixture_contract()
    monkeypatch.setattr(config,'RUN',tmp_path)
    common.write_json(tmp_path/'RESETS_MATERIALIZED.json',fresh)
    child=config.model_cfg(config.effective_cfg(cfg,fresh),6101)
    run=tmp_path/'model_6101'
    for arm in config.ARMS:
        for entry in fresh['resets']:
            row={'reset_seed':entry['seed'],'valid':True,'success':False,'mode':'h6','generations':1,'wall_s':1.,
                 'contract_digest':child['digest'],'initial_state_sha256':entry['initial_state_sha256']}
            common.episode_unit(run,'diagnostic',f'6101|{arm}|{entry["seed"]}',row=row,arrays={'test':np.zeros(1)})
    control.verify_child(cfg,run,6101)


@pytest.mark.parametrize('defect',('missing_unit','wrong_initial_state','foreign_digest'))
def test_verify_child_refuses_incomplete_or_relabelled_evidence(tmp_path,monkeypatch,defect):
    from research.feedback_cycle import control
    cfg,fresh=fixture_contract()
    monkeypatch.setattr(config,'RUN',tmp_path)
    common.write_json(tmp_path/'RESETS_MATERIALIZED.json',fresh)
    child=config.model_cfg(config.effective_cfg(cfg,fresh),6101)
    run=tmp_path/'model_6101'
    victim='baseline_h1'
    for arm in config.ARMS:
        for entry in fresh['resets']:
            row={'reset_seed':entry['seed'],'valid':True,'success':False,'mode':'h6','generations':1,'wall_s':1.,
                 'contract_digest':child['digest'],'initial_state_sha256':entry['initial_state_sha256']}
            if defect=='wrong_initial_state' and arm==victim and entry is fresh['resets'][3]:
                row['initial_state_sha256']='tampered'
            if defect=='foreign_digest' and arm==victim and entry is fresh['resets'][4]:
                row['contract_digest']='another-version'
            if defect=='missing_unit' and arm==victim and entry is fresh['resets'][5]:
                continue
            common.episode_unit(run,'diagnostic',f'6101|{arm}|{entry["seed"]}',row=row,arrays={'test':np.zeros(1)})
    with pytest.raises(ValueError):control.verify_child(cfg,run,6101)


def revision_file(tmp_path,*,sources,contract='contract',new,reason_scope='config',authorization='user note',
                  budget_changed=False,scientific_inputs_changed=False,subdir='runtime_revisions'):
    verification=tmp_path/'VERIFICATION.json'
    verification.parent.mkdir(parents=True,exist_ok=True)
    verification.write_text('{"status": "PASS"}',encoding='utf-8')
    changed=('research\\feedback_cycle\\config.py' if reason_scope=='config'
             else 'research\\feedback_cycle\\worker.py')
    new_sources=dict(sources);new_sources[changed]=new
    path=tmp_path/subdir/'001.json'
    path.parent.mkdir(parents=True,exist_ok=True)
    common.write_json(path,{'schema':'feedback-runtime-repair-v1','original_sources':sources,
        'old_sources':sources,'new_sources':new_sources,'changed_paths':[changed],
        'contract_digest':contract,'user_authorization':authorization,
        'verification_file':str(verification),'verification_sha256':common.sha256_file(verification),
        'budget_changed':budget_changed,'scientific_inputs_changed':scientific_inputs_changed})
    return [path],new_sources


def test_contract_reader_uses_its_own_directory_and_ignores_the_worker_chain(tmp_path,monkeypatch):
    """common.worker_session reads RUN/runtime_revisions with a different identity root."""
    sources={'research\\feedback_cycle\\config.py':'a','research\\feedback_cycle\\worker.py':'b'}
    cfg={'digest':'contract','runtime_sources':sources}
    monkeypatch.setattr(config,'RUN',tmp_path)
    paths,admitted=revision_file(tmp_path,sources=sources,new='a2',subdir='contract_runtime_revisions')
    assert config.accepted_sources(cfg)==admitted
    foreign,_=revision_file(tmp_path/'foreign',sources=sources,contract='another-contract',new='a3')
    (tmp_path/'runtime_revisions').mkdir(parents=True,exist_ok=True)
    (tmp_path/'runtime_revisions'/'001.json').write_bytes(foreign[0].read_bytes())
    assert config.accepted_sources(cfg)==admitted
    with pytest.raises(ValueError,match='append-only'):config.accepted_sources(cfg,paths+foreign)


def test_revision_admits_only_orchestration_and_blocks_the_rest(tmp_path):
    sources={'research\\feedback_cycle\\config.py':'a','research\\feedback_cycle\\worker.py':'b'}
    cfg={'digest':'contract','runtime_sources':sources}
    paths,admitted=revision_file(tmp_path,sources=sources,contract='contract',new='a2')
    assert config.accepted_sources(cfg,paths)==admitted
    outside,_=revision_file(tmp_path/'outside',sources=sources,contract='contract',new='b2',reason_scope='worker')
    with pytest.raises(ValueError,match='scientific or foreign'):config.accepted_sources(cfg,outside)


def test_revision_chain_refuses_forged_or_drifted_repairs(tmp_path):
    sources={'research\\feedback_cycle\\config.py':'a','research\\feedback_cycle\\worker.py':'b'}
    cfg={'digest':'contract','runtime_sources':sources}
    for name,overrides,expect in (
            ('foreign_contract',{'contract':'other'},'append-only'),
            ('no_user_note',{'authorization':''},'append-only'),
            ('budget_raised',{'budget_changed':True},'append-only'),
            ('science_changed',{'scientific_inputs_changed':True},'append-only')):
        paths,_=revision_file(tmp_path/name,sources=sources,new='a2',**overrides)
        with pytest.raises(ValueError,match=expect):config.accepted_sources(cfg,paths)


def test_revision_refuses_a_verification_file_edited_after_recording(tmp_path):
    sources={'research\\feedback_cycle\\config.py':'a','research\\feedback_cycle\\worker.py':'b'}
    cfg={'digest':'contract','runtime_sources':sources}
    paths,_=revision_file(tmp_path,sources=sources,new='a2')
    config.accepted_sources(cfg,paths)
    (tmp_path/'VERIFICATION.json').write_text('{"status": "FAIL"}',encoding='utf-8')
    with pytest.raises(ValueError,match='verification changed'):config.accepted_sources(cfg,paths)


def test_revision_must_chain_from_the_previous_accepted_state(tmp_path):
    sources={'research\\feedback_cycle\\config.py':'a','research\\feedback_cycle\\worker.py':'b'}
    cfg={'digest':'contract','runtime_sources':sources}
    first,step1=revision_file(tmp_path,sources=sources,contract='contract',new='a2')
    second,_=revision_file(tmp_path/'second',sources=sources,contract='contract',new='a3')
    with pytest.raises(ValueError,match='append-only'):config.accepted_sources(cfg,first+second)
    assert config.accepted_sources(cfg,first)==step1

