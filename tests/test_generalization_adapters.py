"""Real source/quality/cache contracts on isolated recorded-array fixtures; no optimizer or policy."""
import copy
import inspect
import json
import sys
import tempfile
import shutil
import unittest
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'src'),str(ROOT/'tests')]
from research.generalization import adapters as a
from research.generalization.contracts import digest,read_json,write_new
from spatial.core import digest as job_digest
from spatial.expert import expert_config,quality_gate
from spatial.expert_data import save_episode
from spatial.student_data import CachedDataset
from test_expert_data import valid_trace


class AdapterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base=tempfile.TemporaryDirectory(dir=ROOT/'.runtime')
        cls.basepath=Path(cls.base.name)
        cls.collection=cls.basepath/'collection'
        config=expert_config();jobs=[];rows=[]
        for i,(split,rejected) in enumerate([('train',False),('train',True),('validation',False)]):
            job={'condition':{'id':'home','kind':'home','delta':[0.,0.]},'seed':120000+i,'split':split}
            trace=valid_trace();trace['cam_top'].fill(i);trace['cam_side'].fill(i)
            trace['qpos']=np.full((21,7),i*.01);trace['joint_state'][:]=i*.01
            meta={'initial_success':False,'capture_rgb':True,'replay_max_error':None if rejected else 0.,'job':job}
            gate=quality_gate(trace,meta,config)
            rows.append(save_episode(cls.collection,job,trace,meta,gate,config));jobs.append(job)
        dataset={'source':'simulation_expert','episodes':[r for r in rows if r['quality']['accepted']],
                 'all_attempts':3,'rejected':1}
        write_new(cls.collection/'manifest.json',{'config':config,'jobs':jobs})
        write_new(cls.collection/'dataset.json',dataset)
        write_new(cls.collection/'gate.json',{'verdict':'PASS','attempted':3,'accepted':2})
        write_new(cls.collection/'terminal.json',{'status':'COMPLETE','attempted':3,'accepted':2,
                                               'dataset_sha256':a.sha(cls.collection/'dataset.json')})
        cls.rows=rows
        cls.imported=a.import_collection(cls.collection,'cohort_01',{'home':1},'new_cohort',[120000,120100])
        catalog={}
        for row in (rows[0],rows[2]):
            cache=cls.basepath/'calibration_cache'/row['id'];cache.mkdir(parents=True)
            hashes={}
            with np.load(row['path'],allow_pickle=False) as arrays:
                for key in ('cam_top','cam_side','joint_state','action_xy'):
                    data=arrays[key][:row['frames']]
                    if not key.startswith('cam_'):data=data.astype(np.float32)
                    path=cache/(key+'.npy');np.save(path,data,allow_pickle=False);hashes[path.name]=a.sha(path)
            write_new(cache/'cache.json',{'source':row['sha256'],'frames':row['frames'],'files':hashes})
            catalog[row['id']]={'id':row['id'],'cell':'home','seed':row['seed'],'split':row['split'],
                                'source_sha256':row['sha256'],'frames':row['frames'],'cache':str(cache),
                                'cache_hash':a.sha(cache/'cache.json')}
        stats={}
        first=catalog[rows[0]['id']]
        for feature,name in [('observation.state','joint_state'),('action','action_xy')]:
            arr=np.load(Path(first['cache'])/(name+'.npy')).astype(np.float64)
            stats[feature]={'mean':arr.mean(0).tolist(),'std':np.maximum(arr.std(0),1e-6).tolist(),
                            'min':arr.min(0).tolist(),'max':arr.max(0).tolist()}
        for camera in ('cam_top','cam_side'):
            stats['observation.images.'+camera]={'mean':np.array([.485,.456,.406]).reshape(3,1,1).tolist(),
                                                'std':np.array([.229,.224,.225]).reshape(3,1,1).tolist()}
        cls.normalization=cls.basepath/'normalization.json'
        write_new(cls.normalization,{'train_ids':[rows[0]['id']],'validation_ids':[rows[2]['id']],
                                     'catalog':catalog,'stats':stats})

    @classmethod
    def tearDownClass(cls):cls.base.cleanup()

    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(dir=ROOT/'.runtime');self.addCleanup(self.temp.cleanup)
        self.tmp=Path(self.temp.name)

    def bundle(self,receipt=None,normalization=None):
        source=normalization or self.normalization
        return a.make_bundle(receipt or self.imported,source,a.sha(source),self.tmp/'bundle')

    def test_all_attempts_are_preserved_and_rejections_not_selected(self):
        receipt=self.imported
        self.assertEqual((receipt['attempted'],receipt['accepted'],receipt['rejected']),(3,2,1))
        self.assertEqual(len(receipt['attempt_ledger']),3)
        self.assertNotIn(self.rows[1]['id'],receipt['candidate_ids'])
        self.assertEqual(len(receipt['validation_ids']),1)

    def test_historical_collection_cannot_be_relabelled_using_new_seed_window(self):
        with self.assertRaisesRegex(ValueError,'relabelled'):
            a.import_collection(self.collection,'new',{'home':1},'new_cohort',[130000,130100])

    def test_insufficient_qualified_quota_refuses(self):
        with self.assertRaisesRegex(ValueError,'incomplete qualified'):
            a.import_collection(self.collection,'new',{'home':2})

    def test_changed_source_bytes_refuse_reuse(self):
        receipt=copy.deepcopy(self.imported)
        name=next(iter(receipt['files']));receipt['files'][name]='0'*64
        with self.assertRaisesRegex(ValueError,'source drift'):self.bundle(receipt)

    def test_duplicate_collection_identity_refuses_independent_cohorts(self):
        other=dict(self.imported,cohort='cohort_02')
        with self.assertRaisesRegex(ValueError,'multiple independent'):
            a.assemble_catalog([self.imported,other],{'cohorts':['cohort_01','cohort_02']})

    def test_historical_import_refuses_new_pilot(self):
        receipt=dict(self.imported,new_cohort_eligible=False)
        with self.assertRaisesRegex(ValueError,'historical imports'):
            a.assemble_catalog([receipt],{'cohorts':['cohort_01']})

    def test_retyped_candidate_list_cannot_turn_validation_into_training(self):
        receipt=copy.deepcopy(self.imported);receipt['candidate_ids']=receipt['validation_ids']
        with self.assertRaisesRegex(ValueError,'source split membership'):self.bundle(receipt)

    def test_heldout_normalization_refuses_even_with_updated_bundle_hash(self):
        payload=read_json(self.normalization);payload['train_ids']=[self.rows[2]['id']]
        payload['validation_ids']=[];path=self.tmp/'leaked.json';write_new(path,payload)
        with self.assertRaisesRegex(ValueError,'held-out'):self.bundle(normalization=path)

    def test_retyped_normalization_values_refuse(self):
        payload=read_json(self.normalization);payload['stats']['action']['mean'][0]+=1.
        path=self.tmp/'wrong.json';write_new(path,payload)
        with self.assertRaisesRegex(ValueError,'normalization mismatch'):self.bundle(normalization=path)

    def test_bundle_loads_through_existing_ACT_dataset_with_padding(self):
        receipt=self.bundle();dataset=CachedDataset(ROOT/receipt['bundle'],[self.rows[0]['id']])
        batch=dataset.batch([(0,19)],'cpu')
        self.assertEqual(tuple(batch['action'].shape),(1,16,2))
        self.assertEqual(tuple(batch['observation.images.cam_top'].shape),(1,3,224,224))
        self.assertEqual(int(batch['action_is_pad'].sum()),15)
        self.assertFalse(bool(batch['action_is_pad'][0,0]))

    def test_new_output_directory_never_overwrites_a_bundle(self):
        self.bundle()
        with self.assertRaises(FileExistsError):self.bundle()

    def test_request_binds_final_checkpoint_and_existing_trainer_signature(self):
        receipt=self.bundle();run=ROOT/'runs'/('l1_fixture_'+self.tmp.name)
        request=a.training_request(receipt,[self.rows[0]['id']],8101,5000,2,run)
        self.assertTrue(request['evaluation_checkpoint'].endswith('step_005000'))
        self.assertEqual(request['checkpoint_rule'],'final_step_not_terminal_best')
        self.assertFalse(request['execution_enabled'])
        _,_,train=a.spatial_modules();inspect.signature(train.train).bind(**request['arguments'])
        self.assertEqual(a.verify_training_request(request,receipt)['verdict'],'PREPARATION_VERIFIED')
        self.assertFalse(run.exists())

    def test_validation_id_cannot_be_a_training_member(self):
        receipt=self.bundle()
        with self.assertRaisesRegex(ValueError,'registered train IDs'):
            a.training_request(receipt,[self.rows[2]['id']],8101,5000,2,ROOT/'runs/l1_not_created')

    def test_changed_request_budget_or_checkpoint_refuses(self):
        receipt=self.bundle();request=a.training_request(receipt,[self.rows[0]['id']],8101,5000,2,
                                                        ROOT/'runs'/('l1_fixture_'+self.tmp.name))
        request['evaluation_checkpoint']='step_001000'
        with self.assertRaisesRegex(ValueError,'request identity'):a.verify_training_request(request,receipt)

    def test_collection_requests_bind_disjoint_cohorts_and_existing_signature(self):
        design=read_json(ROOT/'plans/20260922_long_term_generalization/PILOT_DESIGN.json')
        requests=[a.collection_request(design,cohort,5) for cohort in design['cohorts']]
        all_seeds=[job['seed'] for request in requests for job in request['arguments']['jobs']]
        self.assertEqual(len(all_seeds),192);self.assertEqual(len(all_seeds),len(set(all_seeds)))
        expert,_,_=a.spatial_modules()
        for request in requests:
            inspect.signature(expert.collect).bind(**request['arguments'])
            self.assertEqual(request['attempts'],64);self.assertFalse(request['execution_enabled'])
            self.assertFalse(Path(request['arguments']['run']).exists())

    def test_collection_request_refuses_insufficient_worst_case_budget(self):
        design=read_json(ROOT/'plans/20260922_long_term_generalization/PILOT_DESIGN.json')
        with self.assertRaisesRegex(ValueError,'maximum cost'):
            a.collection_request(design,'cohort_01',1)


class DevelopmentImportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.insert(0,str(ROOT/'scripts'))
        import n9_spatial_eval as n9
        from test_n9_spatial_contract import PROCESSORS
        from test_n9_spatial_resume import committed_episode
        cls.base=tempfile.TemporaryDirectory(dir=ROOT/'.runtime');cls.folder=Path(cls.base.name)
        cls.config=n9.load_config(ROOT/'configs/n9_recovery_check_dev.json')
        cls.source_run=cls.folder/'run';cls.config['rehearsal']['root']=str(cls.source_run.relative_to(ROOT))
        cls.config_path=cls.folder/'config.json';write_new(cls.config_path,cls.config)
        view=n9.rehearsal_view(cls.config)
        for cell in n9.matrix(view):
            model=n9.model_of(view,cell['model_id'])
            identity=n9.cell_identity(view,cell,model,n9.condition_of(view,cell['condition_id']),
                {'processors':PROCESSORS,'code':n9.code_fingerprint(),'seed_base':90920,'count':20})
            jobs=n9.cell_jobs(identity,model['mode']);directory=cls.source_run/cell['id']
            write_new(directory/'manifest.json',identity);write_new(directory/'jobs.json',jobs)
            write_new(directory/'batches.json',n9.batch_plan(jobs,model['batch']))
            for job in jobs:committed_episode(directory,job)
            gate=n9.verify_records(directory,jobs)
            gate.update(jobs_hash=job_digest(jobs),excluded_reset_seeds=[],checkpoint=model['checkpoint'])
            write_new(directory/'gate.json',gate)
        write_new(cls.source_run/'rehearsal_record.json',{'view':'rehearsal','excluded_from_formal_results':True,
                  'cells':[c['id'] for c in n9.matrix(view)],'seed_window':[90920,90939]})

    @classmethod
    def tearDownClass(cls):cls.base.cleanup()

    def test_verified_records_import_and_reproduce_without_loading_a_model(self):
        result=a.import_development_outcomes(self.source_run,self.config_path,'act_d24_3101')
        self.assertEqual(len(result['records']),40)
        self.assertEqual(result['origin'],'verified_n9_development')
        self.assertEqual(a.verify_development_outcomes(result),result)

    def test_retyped_success_cannot_survive_source_reverification(self):
        result=a.import_development_outcomes(self.source_run,self.config_path,'act_d24_3101')
        result['records'][0]['success']=not result['records'][0]['success']
        with self.assertRaisesRegex(ValueError,'no longer reproduces'):a.verify_development_outcomes(result)

    def test_formal_marker_refuses_development_relabelling(self):
        marker=self.source_run/'frozen_protocol.json';write_new(marker,{})
        try:
            with self.assertRaisesRegex(ValueError,'formal or confirmation'):
                a.import_development_outcomes(self.source_run,self.config_path,'act_d24_3101')
        finally:marker.unlink()

    def test_incomplete_checkpoint_refuses(self):
        gate=self.source_run/'eval9_act_d24_3101_home/gate.json';original=gate.read_bytes();gate.unlink()
        try:
            with self.assertRaisesRegex(ValueError,'reverified PASS'):
                a.import_development_outcomes(self.source_run,self.config_path,'act_d24_3101')
        finally:gate.write_bytes(original)


if __name__=='__main__':unittest.main()
