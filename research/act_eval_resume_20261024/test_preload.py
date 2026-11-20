import os
import shutil
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock,patch
from .preload import ensure
from .restore import reference
from research.pusht_formal_eval_20261024.ledger import read,durable_new,digest
from research.act_eval_suffix_20261024 import run_worker

ROOT=Path(__file__).resolve().parents[2]
PLAN=ROOT/'reports/act_eval_resume_20261024/RESTORE_PLAN_001.json'
RESTORED=ROOT/'.runtime/act_eval_resume_20261024/restored002/evaluation'


class PreloadTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(dir=ROOT/'.runtime');self.addCleanup(self.tmp.cleanup)
        self.base=Path(self.tmp.name);self.plan=read(PLAN);self.reader=Mock()

    def check(self,target):
        return ensure(ROOT,self.plan,target,self.plan['contract'],self.plan['decision'],
            self.plan['successor_manifest'],self.reader)

    def test_actual_restored_prefix_accepted_without_download(self):
        ledger=self.check(RESTORED)
        self.assertEqual(ledger.next_unit(),self.plan['next_unit'])
        self.reader.verify_bytes.assert_not_called()

    def test_existing_unverified_folder_cannot_be_treated_as_empty_work(self):
        target=self.base/'evaluation';target.mkdir()
        with self.assertRaises(FileNotFoundError):self.check(target)
        self.reader.verify_bytes.assert_not_called()

    def test_worker_cannot_start_network_restore(self):
        with self.assertRaisesRegex(ValueError,'Bootstrap must restore'):
            ensure(ROOT,self.plan,self.base/'absent',self.plan['contract'],self.plan['decision'],
                self.plan['successor_manifest'],None)

    def test_resume_dispatch_records_only_remaining_376(self):
        from research.act_eval_suffix_20261024.host_io import dispatch
        runtime=SimpleNamespace(execute_code=Mock(return_value=[]))
        run=self.base/'run';private=self.base/'private';run.mkdir();private.mkdir()
        dispatch(runtime,'/content/fixture',dict(task_id='PUSHT-FORMAL-EVAL383-SUFFIX-20261024'),
            run,private,contract=self.plan['contract'],manifest=self.plan['successor_manifest'],
            evidence_root=ROOT,resume_plan=self.plan)
        self.assertEqual(read(run/'COMPUTE_DISPATCH_INTENT.json')['evaluation_episodes'],376)
        runtime.execute_code.assert_called_once()

    def test_inherited_only_pause_does_not_require_new_qualification(self):
        import json
        from research.act_eval_suffix_20261024.closeout import audit
        from research.act_eval_suffix_20261024.small_bundle import prepare,materialize
        base=self.base/'returned'
        shutil.copytree(ROOT/self.plan['predecessor_run']/'RETURNED',base)
        shutil.rmtree(base/'work/qualification')
        for name in ('QUALIFICATION_PROVIDER.json','QUALIFICATION_UPLOAD_INTENT.json'):(base/'work'/name).unlink()
        manifest=self.plan['successor_manifest'];final=read(base/'FINAL.json')
        final['continuation_sha256']=digest(manifest)
        (base/'FINAL.json').write_text(json.dumps(final))
        (base/'work/evaluation/CONTINUATION.json').write_text(json.dumps(dict(manifest_sha256=digest(manifest),
            continuation_id=manifest['continuation_id'],historical_unknown=manifest['historical_unknown'],denominator=384)))
        shutil.copyfile(RESTORED/'RESTORE_VERIFIED.json',base/'work/evaluation/RESTORE_VERIFIED.json')
        prepare(base,self.base/'parts',final['context'])
        materialize(self.base/'parts',self.base/'roundtrip',final['context'])
        def check(plan):return audit(self.base/'roundtrip',self.plan['contract'],self.plan['decision'],
            final['context'],final['worker'],final['launcher'],manifest=manifest,evidence_root=ROOT,
            deployment_identity=final['deployment_identity'],resume_plan=plan)
        self.assertEqual(check(self.plan)['counts'],self.plan['expected_counts'])
        with self.assertRaises(FileNotFoundError):check(None)
        p=self.base/'roundtrip/work/evaluation/RESTORE_VERIFIED.json';p.unlink()
        with self.assertRaises(FileNotFoundError):check(self.plan)

    def test_new_unknown_blocks_continuation(self):
        target=self.base/'evaluation';shutil.copytree(RESTORED,target,copy_function=os.link)
        ledger=self.check(target);ledger.open(ledger.next_unit()['id'])
        with self.assertRaisesRegex(ValueError,'New suffix UNKNOWN'):self.check(target)

    def test_worker_restore_failure_precedes_every_model_load(self):
        manifest=self.base/'CONTINUATION.json';durable_new(manifest,self.plan['successor_manifest'])
        paths={k:self.base/(k+'.json') for k in ('contract','qualification','runtime_manifest')}
        for k,v in [('contract',self.plan['contract']),('qualification',self.plan['decision']),('runtime_manifest',{})]:
            durable_new(paths[k],v)
        config=dict(continuation=reference(ROOT,manifest),resume_prefix=reference(ROOT,PLAN))
        boundary=SimpleNamespace(base=self.base)
        with patch.object(run_worker,'validate',return_value=(paths,self.base/'output')), \
                patch('research.pusht_formal_act_20261024.portable_unit.access_boundary.from_manifest',return_value=boundary), \
                patch('research.pusht_formal_act_20261024.portable_unit.provider_persistence.Publisher.from_manifest'), \
                patch('research.act_eval_resume_20261024.preload.ensure',side_effect=ValueError('restore failed')), \
                patch('research.pusht_formal_eval_20261024.models.load') as load:
            with self.assertRaisesRegex(ValueError,'restore failed'):run_worker.run(ROOT,config)
            load.assert_not_called()
        self.assertFalse((self.base/'output/loads').exists())
