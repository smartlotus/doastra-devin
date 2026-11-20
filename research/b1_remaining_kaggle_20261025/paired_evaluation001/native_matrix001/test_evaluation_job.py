"""CPU lifecycle counterexamples; fixture hooks are not provider evidence."""
from copy import deepcopy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from . import diagnostic_worker, model_diagnostics
from .contract import digest, sha
from .evaluation_job import validate_job, bind_results, run_job, HISTORICAL
from .execution import immutable
from .test_matrix import fixture, REG, seal


def job_fixture():
    matrix=fixture();historical=dict(result_sha256='original',provider_receipt_sha256='original-receipt')
    matrix['offline16']={HISTORICAL:historical};seal(matrix)
    job=dict(schema='doastra.b1.bounded_evaluation_job.v1',matrix_blueprint=matrix,
             historical_reference=historical,phase='development',
             diagnostics={m:dict(inference_seed=135,max_attempted_queries=16,reserved_seconds=10)
                          for m in matrix['models'] if m!=HISTORICAL},
             budget=dict(max_job_seconds=70000,closeout_seconds=100,max_attempted_queries=80),
             diagnostic_worker_sha256=sha(diagnostic_worker.__file__),diagnostic_source_sha256=sha(model_diagnostics.__file__))
    seal_job(job);return job


def seal_job(job):job['job_id']=digest({k:v for k,v in job.items() if k!='job_id'})


class JobTests(unittest.TestCase):
    def test_five_models_eighty_queries_no_historical_replay(self):
        job=job_fixture();self.assertEqual(len(validate_job(job,REG)),5)
        job['diagnostics'][HISTORICAL]=dict(next(iter(job['diagnostics'].values())));seal_job(job)
        with self.assertRaisesRegex(ValueError,'five'):validate_job(job,REG)

    def test_cap_and_nan_and_infinite_budget_rejected(self):
        for value in (79,81):
            job=job_fixture();job['budget']['max_attempted_queries']=value;seal_job(job)
            with self.assertRaises(ValueError):validate_job(job,REG)
        job=job_fixture();job['budget']['max_job_seconds']=10;seal_job(job)
        with self.assertRaisesRegex(ValueError,'fit'):validate_job(job,REG)
        for value in (float('nan'),float('inf')):
            job=job_fixture();job['budget']['max_job_seconds']=value
            with self.assertRaises(ValueError):seal_job(job)

    def test_standalone_diagnostic_rejected(self):
        job=job_fixture();model=next(iter(job['diagnostics']))
        for case in job['matrix_blueprint']['cases'].values():
            if case['model_id']==model:case['disposition']='RETAINED_NO_REPLAY'
        seal(job['matrix_blueprint']);seal_job(job)
        with self.assertRaisesRegex(ValueError,'standalone'):validate_job(job,REG)

    def test_only_real_refs_change_matrix(self):
        job=job_fixture();refs={m:dict(result_sha256=m) for m in job['matrix_blueprint']['models']}
        refs[HISTORICAL]=job['historical_reference'];actual=bind_results(job,refs,REG)
        expected=deepcopy(job['matrix_blueprint']);expected['offline16']=refs;seal(expected)
        self.assertEqual(actual,expected)
        refs[HISTORICAL]={}
        with self.assertRaisesRegex(ValueError,'historical'):bind_results(job,refs,REG)

    def execute_fixture(self,root,*,fail=False,persist_fail=False,stop=False):
        job=job_fixture();events=[];directory=root/'job'
        class Hooks:
            def reserve_job(self,started,*args):
                events.append('reserve_job')
                immutable(started.parent/'JOB_PROVIDER_RECEIPT.json',dict(tier='PROVIDER_API_FULL_BYTE_SHA256_READBACK',
                          file_id='CPU_FIXTURE_NOT_PROVIDER',bytes=started.stat().st_size,sha256=sha(started)))
            def historical_base(self,*args):events.append('historical');return root/'historical'
            def prepare_diagnostic(self,model,job):
                events.append('prepare');base=root/model;base.mkdir();return base
            def run(self,command,base,bound):
                events.append('run');self_test.assertEqual(bound,10)
                self_test.assertIn('diagnostic_worker',command[2])
                immutable(base/'DIAGNOSTIC_WORKER_RESULT.json',dict(status='OFFLINE16_COMPLETE',
                          job_id=job['job_id'],model_id=base.name,attempted_queries=16))
                if stop:(directory/'STOP').touch()
                return 2 if fail else 0
            def persist_diagnostic(self,*args):
                events.append('persist_diagnostic')
                if persist_fail:raise RuntimeError('provider uncertainty')
                return dict(persistence_kind='ARCHIVE_MEMBER',result_sha256='fixture')
            def native_hooks(self,*args):events.append('native_hooks');return object()
            def persist_job(self,*args):events.append('persist_job')
        self_test=self
        with patch(__package__+'.evaluation_job.verify_diagnostic'),patch(__package__+'.evaluation_job.verify_full_diagnostic'),patch(__package__+'.evaluation_job.run_phase',return_value=[dict(status='VALID',full_success=False)]):
            result=run_job(job,REG,directory,Hooks())
        return result,events,job,directory

    def test_complete_order_and_valid_false_not_reclassified(self):
        with tempfile.TemporaryDirectory() as td:
            result,events,_,_=self.execute_fixture(Path(td))
            self.assertEqual(events[:2],['reserve_job','historical'])
            self.assertEqual(events.count('run'),5)
            self.assertEqual(events.count('persist_diagnostic'),5)
            self.assertEqual(events[-2:],['native_hooks','persist_job'])
            self.assertFalse(result['native_outcomes'][0]['full_success'])

    def test_failed_child_persisted_and_never_replayed(self):
        with tempfile.TemporaryDirectory() as td:
            result,events,job,directory=self.execute_fixture(Path(td),fail=True)
            self.assertEqual(events.count('run'),1)
            self.assertEqual(events[-2:],['persist_diagnostic','persist_job'])
            self.assertEqual(result['status'],'JOB_STOPPED_OR_UNKNOWN_NO_REPLAY')
            with self.assertRaisesRegex(RuntimeError,'no automatic replay'):
                run_job(job,REG,directory,object())

    def test_persistence_uncertainty_blocks_native_and_successor(self):
        with tempfile.TemporaryDirectory() as td:
            result,events,_,_=self.execute_fixture(Path(td),persist_fail=True)
            self.assertEqual(events.count('run'),1);self.assertNotIn('native_hooks',events)
            self.assertEqual(result['error']['message'],'provider uncertainty')

    def test_stop_after_query_still_persists_no_successor(self):
        with tempfile.TemporaryDirectory() as td:
            result,events,_,_=self.execute_fixture(Path(td),stop=True)
            self.assertEqual(events.count('run'),1);self.assertNotIn('native_hooks',events)
            self.assertEqual(result['error']['message'],'STOP_NO_REPLAY')

    def test_preexisting_stop_no_reservation(self):
        with tempfile.TemporaryDirectory() as td:
            directory=Path(td);(directory/'STOP').touch()
            with self.assertRaisesRegex(RuntimeError,'STOP'):
                run_job(job_fixture(),REG,directory,object())
            self.assertFalse((directory/'JOB_STARTED.json').exists())

    def test_archive_requires_started_records(self):
        import tarfile
        from .evaluation_job import verify_full_diagnostic
        with tempfile.TemporaryDirectory() as td:
            base=Path(td);out=base/'model_offline16';out.mkdir()
            names=['OPENED.json','RESULT.json']+[f'FRAME_{i:02d}_{kind}.json' for i in range(16) for kind in ('STARTED','RESULT')]
            for name in names:(out/name).write_text('{}')
            archive=base/'full.tar'
            with tarfile.open(archive,'w') as stream:
                for name in names:stream.add(out/name,arcname='offline_prefix/'+name)
            verify_full_diagnostic(base,dict(archive_path='full.tar'))
            with tarfile.open(base/'missing.tar','w') as stream:
                for name in names[1:]:stream.add(out/name,arcname='offline_prefix/'+name)
            with self.assertRaisesRegex(ValueError,'Complete34'):
                verify_full_diagnostic(base,dict(archive_path='missing.tar'))

    def test_actual_diagnose_counts_attempts_and_preserves_partial_failure(self):
        import numpy as np
        from types import SimpleNamespace
        rows=[dict(frame=i,known_goal_xy=[0,0],past_accepted_actions=list(range(i)),
                   memory_channel_before_action=[0,0]) for i in range(16)]
        contract=dict(rows=rows,memory_module_sha256='memory')
        arrays={'action':np.zeros((16,4)),'observation.state':np.zeros((16,6)),
                'observation.images.cam_top':np.zeros((16,1)), 'observation.images.cam_side':np.zeros((16,1))}
        for failing in (False,True):
            with tempfile.TemporaryDirectory() as td:
                class Student:
                    identity=dict(model_id='dose120_seed886101',model_sha256='weights')
                    stats={};memory_module=SimpleNamespace(__file__='memory')
                    policy=SimpleNamespace(reset=lambda:None)
                    memory=SimpleNamespace(reset=lambda:None,commit=lambda x:None,channel=lambda:np.zeros(2))
                    calls=0
                    def reset(self,*args):self.generated_H16_chunks=0
                    def propose(self,*args):
                        self.calls+=1
                        if failing and self.calls==8:raise RuntimeError('inference interrupted')
                        self.generated_H16_chunks=1
                        return dict(raw_action=np.zeros(4),memory_before=np.zeros(2))
                student=Student();out=Path(td)/'output'
                with patch.object(model_diagnostics,'inputs',return_value=(contract,arrays)),patch.object(model_diagnostics,'digest',return_value='stats'),patch.object(model_diagnostics,'sha',return_value='memory'):
                    def run():return model_diagnostics.diagnose(td,'contract',out,student,
                        model_sha256='weights',stats_sha256='stats',boundary=SimpleNamespace(ensure=lambda:None))
                    if failing:
                        with self.assertRaisesRegex(RuntimeError,'interrupted'):run()
                        self.assertFalse((out/'RESULT.json').exists())
                    else:self.assertEqual(run()['model_queries'],16)
                self.assertEqual(len(list(out.glob('FRAME_*_STARTED.json'))),8 if failing else 16)
                self.assertEqual(len(list(out.glob('FRAME_*_RESULT.json'))),7 if failing else 16)
                self.assertEqual(student.generated_H16_chunks,0)
                with self.assertRaises(FileExistsError):out.mkdir(exist_ok=False)


if __name__=='__main__':unittest.main()
