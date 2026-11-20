import json
from pathlib import Path
import tempfile
import unittest
import tarfile
from types import SimpleNamespace
from unittest.mock import patch
from .training_delivery import inspect,sha,save
from .failure_archive import select

ROOT=Path(__file__).resolve().parents[2]


class DeliveryTests(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory(dir=ROOT/'.runtime');self.addCleanup(tmp.cleanup);self.base=Path(tmp.name)
        self.owner=dict(pid=10,start_ticks=20,boot_id='fixture')
        self.write('CHILD_TREE_CLOSED.json',dict(status='EXACT_CHILD_PROCESS_GROUP_EMPTY',members=[],original_child=self.owner))
        self.write('JOB_EXIT.json',dict(child=self.owner,exit_code=0,stdout_closed=True))
        provider=dict(status='B1_FULL_STATE_PROVIDER_VERIFIED',step=10000,line='b1',file_id='fixture',tier='PROVIDER_API_FULL_BYTE_SHA256_READBACK')
        self.write('TRAINING_RESULT.json',dict(status='NEXT_FORMAL10000_COMPLETE_EXPORT_PENDING',model_id='dose120_seed886101',formal_optimizer_updates=10000,qualification_optimizer_updates=3,provider=provider))
        archive=self.base/'first_inference.tar.gz';archive.write_bytes(b'synthetic bytes; no model calls')
        self.write('first_inference.EXPORT.json',dict(status='NEXT_FIXED10000_INFERENCE_EXPORTED_EVALUATION_PENDING',
            model=dict(id='dose120_seed886101',dose=120,seed=886101),provider_checkpoint=provider,archive=str(archive),bytes=archive.stat().st_size,sha256=sha(archive)))
        argv=[str(self.base/'venv/bin/python'),'-B','-m','research.b1_remaining_20261024.model_export',
            '--base',str(self.base),'--root',str(self.base/'deployment'),'--destination',str(self.base/'first_inference')]
        self.write('cold_children/NEXT_EXPORT/INTENT.json',dict(argv=argv))
        self.write('cold_children/NEXT_EXPORT/OWNER.json',self.owner)
        self.write('cold_children/NEXT_EXPORT/EXIT.json',dict(child=self.owner,exit_code=0,stdout_closed=True))

    def write(self,name,value):
        p=self.base/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(value))

    def change(self,name,key,value):
        x=json.loads((self.base/name).read_text());x[key]=value;self.write(name,x)

    def test_closed_next_model_export_is_accepted_without_student_episode(self):
        training,exported,path=inspect(self.base)
        self.assertEqual(training['formal_optimizer_updates'],10000)
        self.assertEqual(exported['model']['dose'],120)
        self.assertFalse((self.base/'native').exists())

    def test_live_group_refuses_delivery(self):
        self.change('CHILD_TREE_CLOSED.json','members',[self.owner])
        with self.assertRaises(ValueError):inspect(self.base)

    def test_failed_export_child_refuses_delivery(self):
        self.change('cold_children/NEXT_EXPORT/EXIT.json','exit_code',7)
        with self.assertRaises(ValueError):inspect(self.base)

    def test_wrong_model_refuses_delivery(self):
        self.change('first_inference.EXPORT.json','model',dict(id='dose30_seed886101',dose=30,seed=886101))
        with self.assertRaises(ValueError):inspect(self.base)

    def test_changed_inference_archive_refuses_delivery(self):
        (self.base/'first_inference.tar.gz').write_bytes(b'changed')
        with self.assertRaises(ValueError):inspect(self.base)

    def test_failure_selection_preserves_original_compressed_bytes(self):
        files,_=select(self.base)
        self.assertEqual(files['first_inference.tar.gz'].read_bytes(),b'synthetic bytes; no model calls')

    def test_actual_archive_roundtrip_and_provider_reference(self):
        self.write('deployment/manifest.json',{})
        def put(path,generation,limit,closeout):
            self.assertTrue(closeout);self.assertLess(path.stat().st_size,limit)
            with tarfile.open(path) as tf:
                self.assertEqual(tf.extractfile('first_inference.tar.gz').read(),b'synthetic bytes; no model calls')
                summary=json.load(tf.extractfile('SUMMARY.json'))
                self.assertEqual(summary['formal_optimizer_updates'],10000)
                self.assertEqual(summary['historical_formal_updates_not_charged_here'],10000)
                for name,ref in summary['included'].items():
                    import hashlib
                    raw=tf.extractfile(name).read()
                    self.assertEqual(hashlib.sha256(raw).hexdigest(),ref['sha256'])
            return dict(file_id='fixture-object',sha256=sha(path),bytes=path.stat().st_size)
        objects=SimpleNamespace(store=SimpleNamespace(private=self.base/'provider_private'),put=put)
        boundary=SimpleNamespace(base=self.base,inflight=False,ensure=lambda:None,controlled=SimpleNamespace(objects=objects))
        with patch('research.b1_remaining_20261024.training_delivery.create',return_value=(None,boundary)),patch('research.b1_remaining_20261024.training_delivery.restore_exchange'):
            receipt=save(self.base,dict(notebook_uuid='fixture-uuid'),dict(task_id='fixture'))
        self.assertEqual(receipt['status'],'NEXT_MODEL_OUTPUTS_PROVIDER_VERIFIED')
        self.assertEqual(receipt['development_episodes'],0)
        self.assertFalse(receipt['release_eligible'])
