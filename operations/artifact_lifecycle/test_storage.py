"""Real temporary files on the project volume; no research artifacts mutated."""
from pathlib import Path
import importlib.util
import os
import stat
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[2]
spec=importlib.util.spec_from_file_location('storage_tested',ROOT/'.agents/skills/evidence-research-workflow/scripts/storage.py')
s=importlib.util.module_from_spec(spec);spec.loader.exec_module(s)


class StorageTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(dir=ROOT/'.runtime');self.root=Path(self.temp.name)
        (self.root/'closed').mkdir();s.atomic(self.root/'proof.json',dict(status='COMPLETE'))
    def tearDown(self):
        # Only isolated fixture paths are cleared; readonly aliases share mode.
        for p in self.root.rglob('*'):
            if p.is_file():os.chmod(p,stat.S_IWRITE|stat.S_IREAD)
        self.root.resolve().relative_to((ROOT/'.runtime').resolve())
        self.temp.cleanup()
    def plan(self,items):
        return dict(schema='stage-storage-v1',id='fixture',authority='USER_STAGE_RETENTION_20261018',
            allowed_roots=['closed'],protected_prefixes=['closed/final.pt'],max_wall_s=30,free_floor_bytes=0,
            minimum_archive_gain_bytes=1,closed_stage_proofs=[dict(path='proof.json',sha256=s.sha(self.root/'proof.json'),expect={'status':'COMPLETE'})],items=items)
    def item(self,path,action='hardlink',**fields):
        p=self.root/path
        return dict(path=path,action=action,bytes=p.stat().st_size,sha256=s.sha(p),**fields)
    def test_hardlink_keeps_all_paths_bytes_and_restores_independent_copy(self):
        data=b'research-state'*8000
        for name in ('a','b','c'):(self.root/'closed'/name).write_bytes(data)
        items=[self.item('closed/'+n,canonical='closed/a',role='immutable_duplicate') for n in ('b','c')]
        result=s.apply(self.root,self.plan(items),'report')
        self.assertEqual(result['logical_reclaimed_bytes'],2*len(data))
        self.assertEqual(s.read(self.root/'report/STATUS.json')['committed'],2)
        for name in ('a','b','c'):
            self.assertEqual((self.root/'closed'/name).read_bytes(),data)
            self.assertTrue(os.path.samefile(self.root/'closed/a',self.root/'closed'/name))
        s.restore(self.root,result['items'][0],'restored/b')
        self.assertEqual((self.root/'restored/b').read_bytes(),data)
        self.assertFalse(os.path.samefile(self.root/'closed/a',self.root/'restored/b'))
    def test_changed_candidate_refused_without_touching_original(self):
        for name in ('a','b'):(self.root/'closed'/name).write_bytes(b'original')
        plan=self.plan([self.item('closed/b',canonical='closed/a',role='immutable_duplicate')])
        (self.root/'closed/b').write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError,'Candidate changed'):s.apply(self.root,plan,'report')
        self.assertEqual((self.root/'closed/b').read_bytes(),b'changed')
    def test_active_proof_or_protected_endpoint_refused(self):
        p=self.root/'closed/final.pt';p.write_bytes(b'final')
        with self.assertRaisesRegex(ValueError,'Protected'):s.validate(self.root,self.plan([self.item('closed/final.pt',action='gzip',role='cold_intermediate',restore_required_before_read=True)]))
        plan=self.plan([]);s.atomic(self.root/'proof.json',dict(status='RUNNING'))
        with self.assertRaisesRegex(ValueError,'closure proof changed'):s.apply(self.root,plan,'report')
    def test_lossless_archive_roundtrip_two_files_and_no_overwrite(self):
        items=[]
        for name in ('one.pt','two.pt'):
            (self.root/'closed'/name).write_bytes(b'full optimizer and RNG bytes'*10000)
            items.append(self.item('closed/'+name,action='gzip',role='cold_intermediate',restore_required_before_read=True))
        result=s.apply(self.root,self.plan(items),'report')
        self.assertEqual(len(result['items']),2)
        for index,record in enumerate(result['items']):
            self.assertFalse((self.root/record['path']).exists())
            s.restore(self.root,record,record['path']);self.assertEqual(s.sha(self.root/record['path']),record['sha256'])
            with self.assertRaises(FileExistsError):s.restore(self.root,record,record['path'])
    def test_cache_requires_recipe_and_never_accepts_scientific_suffix(self):
        (self.root/'closed/cache.tmp').write_bytes(b'cache');(self.root/'closed/input.txt').write_bytes(b'input')
        item=self.item('closed/cache.tmp',action='drop_cache',role='regenerable_cache',regenerate_command='fixture',inputs_sha256={'closed/input.txt':s.sha(self.root/'closed/input.txt')})
        with self.assertRaisesRegex(ValueError,'Cache disposal disabled'):s.apply(self.root,self.plan([item]),'denied')
        accept=lambda root,item:(root/'closed/input.txt').read_bytes()==b'input' and (root/item['path']).read_bytes()==b'cache'
        result=s.apply(self.root,self.plan([item]),'report',cache_admission=accept);self.assertFalse((self.root/'closed/cache.tmp').exists())
        (self.root/'closed/data.npy').write_bytes(b'raw data')
        item=self.item('closed/data.npy',action='drop_cache',role='regenerable_cache',regenerate_command='fixture',inputs_sha256={'closed/input.txt':s.sha(self.root/'closed/input.txt')})
        with self.assertRaisesRegex(ValueError,'Scientific artifacts'):s.validate(self.root,self.plan([item]))
    def test_escape_and_symlink_refused(self):
        with self.assertRaises(ValueError):s.inside(self.root,'../forbidden',False)
        with self.assertRaises(ValueError):s.inside(self.root,'C:/forbidden',False)
        try:(self.root/'closed/link').symlink_to(self.root/'proof.json')
        except OSError:return  # Windows may disallow symlink creation for this user.
        with self.assertRaisesRegex(ValueError,'Symlink'):s.inside(self.root,'closed/link')
    def test_no_automatic_replay_and_no_gain_keeps_original(self):
        (self.root/'closed/noise.pt').write_bytes(os.urandom(1000))
        item=self.item('closed/noise.pt',action='gzip',role='cold_intermediate',restore_required_before_read=True)
        result=s.apply(self.root,self.plan([item]),'report')
        self.assertEqual(result['items'][0]['status'],'NO_COMPRESSION_GAIN_ORIGINAL_KEPT')
        self.assertTrue((self.root/'closed/noise.pt').exists())
        with self.assertRaises(FileExistsError):s.apply(self.root,self.plan([item]),'report')

    def test_stop_keeps_original_and_corrupt_archive_is_not_accepted(self):
        from unittest.mock import patch
        import io
        (self.root/'closed/prior.pt').write_bytes(b'checkpoint'*10000)
        item=self.item('closed/prior.pt',action='gzip',role='cold_intermediate',restore_required_before_read=True)
        plan=self.plan([item]);plan['stop_paths']=['STOP'];(self.root/'STOP').write_text('stop')
        with self.assertRaisesRegex(RuntimeError,'STOP'):s.apply(self.root,plan,'stopped')
        self.assertTrue((self.root/'closed/prior.pt').exists());(self.root/'STOP').unlink()
        with patch.object(s.gzip,'open',return_value=io.BytesIO(b'bad decoded bytes')):
            with self.assertRaisesRegex(ValueError,'roundtrip differs'):s.apply(self.root,plan,'corrupt')
        self.assertTrue((self.root/'closed/prior.pt').exists())

    def test_project_stage_handover_refuses_active_training(self):
        from unittest.mock import patch
        from operations.artifact_lifecycle import control
        s.atomic(self.root/'runs/state_robust_p2_recovery_v3_20261018/BUDGET.json',dict(evaluation_started=False))
        with patch.object(control,'ROOT',self.root):
            with self.assertRaisesRegex(RuntimeError,'evaluation stage has not started'):control.phase_training_to_evaluation()

    def qualified_fixture(self):
        import json,hashlib
        run=self.root/'runs/state_robust_p2_recovery_v3_20261018';folder=run/'models/FULL';folder.mkdir(parents=True)
        (folder/'final.pt').write_bytes(b'final pinned bytes');prior=folder/'state_04500.pt';prior.write_bytes(b'full optimizer RNG bytes'*100000)
        s.atomic(prior.with_suffix('.json'),dict(step=4500,sha256=s.sha(prior)))
        plan=self.root/'plans/20261018_state_robust_visual_control/recovery_v3';plan.mkdir(parents=True)
        c=dict(model_order=['FULL'],sources=['A'],seeds=[7101],source_hashes={},inherited={'retained_roots':[]},
            caps=dict(free_floor_bytes=0,checkpoint_temp_bytes=1024**2,output_bytes=10*1024**2))
        digest=hashlib.sha256(json.dumps(c,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode()).hexdigest();c['digest']=digest
        protocol=dict(source_hashes={},training_digest=digest,roots=[123],assets={f'A__{arm}__7101':dict(path=str(folder/'final.pt'),sha256=s.sha(folder/'final.pt'),step=5000) for arm in ('FULL','MASK')})
        protocol['digest']=hashlib.sha256(json.dumps(protocol,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode()).hexdigest()
        completed={};rows=[]
        for arm in ('FULL','MASK'):
            key=f'qualification|A|{arm}|7101|123|home'
            row=dict(key=key,source_id='A',arm=arm,seed=7101,root=123,condition='home',contract_digest=digest,engineering_only=True,
                steps=6,valid=True,initial_fingerprint='1'*64,served_predictions=6,native_ACT_predictions=16,actual_native_counts=dict(controls=6,physics=300,renders=16,queries=1))
            receipt=run/'evaluation_qualification'/(arm+'.json');receipt.parent.mkdir(exist_ok=True)
            receipt.with_suffix('.npz').write_bytes(b'fixture saved native bytes')
            s.atomic(receipt,dict(row=row,arrays_sha256=s.sha(receipt.with_suffix('.npz'))))
            completed[key]=dict(receipt=str(receipt),sha256=s.sha(receipt));rows.append(row)
        s.atomic(plan/'CONTRACT.json',c);s.atomic(plan/'EVALUATION_PROTOCOL.json',protocol)
        s.atomic(run/'BUDGET.json',dict(status='COMPLETE',contract_digest=digest,evaluation_started=True,pending=None,session_open=None,evaluation_completed=completed,evaluation_protocol_digest=protocol['digest']))
        s.atomic(run/'TRAINING_RESULT.json',dict(status='TRAINING_COMPLETE',contract_digest=digest))
        s.atomic(run/'NATIVE_EVALUATOR_QUALIFICATION.json',dict(status='PASS_TWO_SIX_CONTROL_PREFIXES',rows=rows,endpoint_assets={arm:protocol['assets'][f'A__{arm}__7101'] for arm in ('FULL','MASK')}))
        s.atomic(self.root/'reports/state_robust_visual_control_20261018/endpoint_audits/ALL8.json',dict(status='PASS_ALL8_SAVED_ENDPOINTS',contract_digest=digest))
        s.atomic(run/'RESULT.json',dict(status='COMPLETE'));s.atomic(run/'EVALUATION_CLEANUP.json',dict(status='SUCCESS'))
        s.atomic(run/'EVALUATION_COMPLETE.json',dict(status='COMPLETE',contract_digest=digest,evaluation_protocol_digest=protocol['digest'],
            result_sha256=s.sha(run/'RESULT.json'),budget_sha256=s.sha(run/'BUDGET.json'),cleanup_sha256=s.sha(run/'EVALUATION_CLEANUP.json')))
        return run,folder,prior

    def test_stage_handover_preserves_final_and_archives_verified_prior_after_qualification(self):
        from unittest.mock import patch
        from operations.artifact_lifecycle import control
        run,folder,prior=self.qualified_fixture()
        with patch.object(control,'ROOT',self.root):result=control.phase_training_to_evaluation()
        self.assertEqual(result['status'],'COMPLETE');self.assertFalse(prior.exists())
        self.assertEqual((folder/'final.pt').read_bytes(),b'final pinned bytes')
        s.restore(self.root,result['items'][0],prior.relative_to(self.root).as_posix())
        self.assertEqual(prior.read_bytes(),b'full optimizer RNG bytes'*100000)

    def test_active_evaluation_growth_defers_archive_and_stale_qualification_refused(self):
        from unittest.mock import patch
        from operations.artifact_lifecycle import control
        run,folder,prior=self.qualified_fixture();b=s.read(run/'BUDGET.json');b['status']='RUNNING';s.atomic(run/'BUDGET.json',b)
        with patch.object(control,'ROOT',self.root):result=control.phase_training_to_evaluation()
        self.assertEqual(result['status'],'DEFERRED_NO_MUTATION_UNRESERVED_EVALUATION_GROWTH');self.assertTrue(prior.exists())
        q=s.read(run/'NATIVE_EVALUATOR_QUALIFICATION.json');q['endpoint_assets']['MASK']['sha256']='wrong';s.atomic(run/'NATIVE_EVALUATOR_QUALIFICATION.json',q)
        with patch.object(control,'ROOT',self.root):
            with self.assertRaisesRegex(ValueError,'endpoint identity mismatch'):control.phase_training_to_evaluation()

    def test_interrupted_hardlink_is_reconciled_without_replacement_replay(self):
        from unittest.mock import patch
        import json
        for name in ('a','b'):(self.root/'closed'/name).write_bytes(b'unchanged checkpoint')
        plan=self.plan([self.item('closed/b',canonical='closed/a',role='immutable_duplicate')]);original=s.os.replace
        def interrupted(source,target):
            original(source,target)
            if Path(target)==self.root/'closed/b':raise OSError('fixture after link replace')
        with patch.object(s.os,'replace',interrupted):
            with self.assertRaisesRegex(OSError,'after link replace'):s.apply(self.root,plan,'report')
        record=json.loads((self.root/'report/JOURNAL.jsonl').read_text().splitlines()[-1])
        recovered=s.reconcile_link(self.root,plan,record,'reconciliation.json')
        self.assertEqual(recovered['status'],'SHARED_IMMUTABLE_BYTES');self.assertTrue(os.path.samefile(self.root/'closed/a',self.root/'closed/b'))
        self.assertFalse((self.root/'closed/b').stat().st_mode&stat.S_IWRITE)
        self.assertFalse((self.root/'report/RESULT.json').exists())

    def test_csv_failure_never_publishes_complete_and_inventory_corruption_refused(self):
        from unittest.mock import patch
        with patch.object(s.csv.DictWriter,'writeheader',side_effect=OSError('fixture CSV failed')):
            with self.assertRaisesRegex(OSError,'CSV failed'):s.apply(self.root,self.plan([]),'failed')
        self.assertFalse((self.root/'failed/RESULT.json').exists())
        with self.assertRaisesRegex(ValueError,'ERROR overrides'):s.completion(self.root,'failed')
        plan=self.plan([]);plan['authority']='destination-explicit-user-authorization';s.apply(self.root,plan,'good');s.completion(self.root,'good')
        (self.root/'good/FILES.csv').write_text('changed')
        with self.assertRaisesRegex(ValueError,'mismatch'):s.completion(self.root,'good')

    def test_interruption_after_unlink_still_restores_from_verified_journal(self):
        from unittest.mock import patch
        import json
        p=self.root/'closed/prior.pt';data=b'optimizer RNG payload'*10000;p.write_bytes(data)
        item=self.item('closed/prior.pt',action='gzip',role='cold_intermediate',restore_required_before_read=True)
        original=Path.unlink
        def interrupted(path,*a,**kw):
            result=original(path,*a,**kw)
            if path==p:raise OSError('fixture interruption after unlink')
            return result
        with patch.object(Path,'unlink',interrupted):
            with self.assertRaisesRegex(OSError,'after unlink'):s.apply(self.root,self.plan([item]),'report')
        self.assertFalse(p.exists());self.assertFalse((self.root/'report/RESULT.json').exists())
        record=json.loads((self.root/'report/JOURNAL.jsonl').read_text().splitlines()[-1])
        s.restore(self.root,record,'closed/prior.pt');self.assertEqual(p.read_bytes(),data)

    def test_existing_handover_request_is_not_reported_as_new_or_replayed(self):
        from unittest.mock import patch
        from operations.artifact_lifecycle import control
        s.atomic(self.root/'.runtime/artifact_lifecycle/p2_handover/REQUEST.json',dict(old='unverified'))
        with patch.object(control,'ROOT',self.root),patch.object(control.subprocess,'run',side_effect=AssertionError('must not dispatch')):
            result=control.queue_handover({})
        self.assertEqual(result['status'],'ALREADY_PRESENT_UNVERIFIED')

    def test_pair_initial_fingerprint_mismatch_refused(self):
        from unittest.mock import patch
        from operations.artifact_lifecycle import control
        run,folder,prior=self.qualified_fixture();q=s.read(run/'NATIVE_EVALUATOR_QUALIFICATION.json')
        q['rows'][1]['initial_fingerprint']='2'*64;s.atomic(run/'NATIVE_EVALUATOR_QUALIFICATION.json',q)
        with patch.object(control,'ROOT',self.root):
            with self.assertRaisesRegex(ValueError,'paired initial fingerprints'):control.phase_training_to_evaluation()
        self.assertTrue(prior.exists())

    def test_post_closure_hook_runs_existing_cli_once_and_verifies_storage(self):
        from types import SimpleNamespace
        from operations.artifact_lifecycle.closure_hook import after_evaluation
        run,folder,prior=self.qualified_fixture();output=self.root/'wrapper';calls=[]
        def invoke(command,**kw):
            calls.append(command);self.assertEqual(command[-1],'stage-handover');self.assertEqual(kw['timeout'],660)
            s.apply(self.root,self.plan([]),(run.relative_to(self.root)/'cold_archive/p2_training_to_evaluation').as_posix())
            return SimpleNamespace(returncode=0)
        result=after_evaluation(self.root,run,output,lambda _:s.read(run/'EVALUATION_COMPLETE.json'),invoke)
        self.assertEqual(result['status'],'COMPLETE_VERIFIED_POST_CLOSURE_STORAGE');self.assertEqual(len(calls),1)
        again=after_evaluation(self.root,run,output,lambda _:s.read(run/'EVALUATION_COMPLETE.json'),invoke)
        self.assertEqual(again['status'],'ALREADY_INVOKED_NO_REPLAY');self.assertEqual(len(calls),1)

    def test_post_closure_verification_failure_does_not_invoke_or_affect_research(self):
        from operations.artifact_lifecycle.closure_hook import after_evaluation
        def refuse(_):raise ValueError('fixture scientific completion not accepted')
        def never(*a,**kw):raise AssertionError('must not invoke maintenance')
        run=self.root/'run';run.mkdir()
        result=after_evaluation(self.root,run,self.root/'wrapper',refuse,never)
        self.assertEqual(result['status'],'DEFERRED_POST_CLOSURE_STORAGE');self.assertTrue(result['research_exit_unchanged'])

    def test_post_closure_timeout_is_finite_and_never_replayed(self):
        from operations.artifact_lifecycle.closure_hook import after_evaluation
        import subprocess
        run,folder,prior=self.qualified_fixture();calls=[]
        def timeout(*a,**kw):calls.append(1);raise subprocess.TimeoutExpired('fixture maintenance',660)
        result=after_evaluation(self.root,run,self.root/'wrapper',lambda _:s.read(run/'EVALUATION_COMPLETE.json'),timeout)
        self.assertEqual(result['status'],'DEFERRED_POST_CLOSURE_STORAGE');self.assertTrue(prior.exists())
        again=after_evaluation(self.root,run,self.root/'wrapper',lambda _:s.read(run/'EVALUATION_COMPLETE.json'),timeout)
        self.assertEqual(again['status'],'ALREADY_INVOKED_NO_REPLAY');self.assertEqual(len(calls),1)


if __name__=='__main__':unittest.main(verbosity=2)
