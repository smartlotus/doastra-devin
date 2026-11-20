"""Offline renderer/input integration only; fixtures are not scientific evidence."""
import ast
import copy
import json
import os
from pathlib import Path
import sys
import tempfile
import textwrap
import time
from types import SimpleNamespace
import unittest

from research.pusht_formal_act_20261024.portable_unit.manifest import read, sha, digest
from research.b1_exposure_screen_20261025.staging import CONTRACT_ID
from .prepare_unit import ROOT, TIMING, prepare, source_bundle
from .predecessor_input import ACCEPTED, bind, resolve
from .segment_schedule import build
from .segment_controller import initialize, accept


class PreparationTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(dir=ROOT/'.runtime')
        self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)
        self.units=build(read(ROOT/'.runtime/b1_remaining_kaggle_20261025/original_inputs001/cubeplace_contract.json'),
                         read(ROOT/'reports/b1_remaining_kaggle_20261025/COMPLETED_PREFIX_001.json'))['units']
        self.revision=source_bundle()[3]

    def predecessor(self):
        folder=self.root/'input';folder.mkdir()
        capsule=folder/'state.pt';capsule.write_bytes(b'fixture, not an ACT state')
        unit=self.units[0]
        receipt=dict(status=ACCEPTED,tier='KAGGLE_VERSIONED_OUTPUT_FULL_BYTE_HOST_READBACK',
            provider_artifact_verified=True,successor_admitted=False,unit=unit,
            cumulative_model_step=0,runtime_revision_sha256=self.revision,
            identity=digest(dict(contract_id=CONTRACT_ID,model=unit['model'],runtime_revision_sha256=self.revision)),
            provider=dict(kernel_id=123,version=1,ref='lotus30/fixture-not-submitted',notebook_sha256='a'*64),
            archive_sha256='b'*64,archive_bytes=10240,
            predecessor=None,
            capsule_bytes=capsule.stat().st_size,capsule_sha256=sha(capsule))
        path=folder/'B1_PREDECESSOR_ACCEPTANCE.json';path.write_text(json.dumps(receipt))
        self.controller=self.root/'CONTROLLER.json'
        contract=read(ROOT/'.runtime/b1_remaining_kaggle_20261025/original_inputs001/cubeplace_contract.json')
        prefix=read(ROOT/'reports/b1_remaining_kaggle_20261025/COMPLETED_PREFIX_001.json')
        initialize(self.controller,contract=contract,prefix=prefix,runtime_revision_sha256=self.revision,budget=105600)
        accept(self.controller,contract=contract,prefix=prefix,receipt=receipt)
        return path,capsule

    def test_four_fresh_boundaries_render_without_mutating_initial0(self):
        historical=ROOT/'research/b1_remaining_kaggle_20261025/segment_initial0_001.ipynb'
        before=sha(historical)
        for index in (0,11,22,33):
            folder=self.root/str(index)
            result=prepare(self.units[index]['id'],folder)
            self.assertEqual(result['unit'],self.units[index])
            self.assertIsNone(result['predecessor'])
            self.assertFalse(result['provider_submission_allowed'])
            code=''.join(read(folder/'notebook.ipynb')['cells'][0]['source'])
            ast.parse(code)
            self.assertEqual(result['notebook_sha256'],sha(folder/'notebook.ipynb'))
        self.assertEqual(sha(historical),before)

    def test_training_requires_real_predecessor_before_creating_output(self):
        for unit in self.units:
            if unit['fresh_initialization']:continue
            with self.assertRaises(ValueError):prepare(unit['id'],self.root/'rejected')
        self.assertFalse((self.root/'rejected').exists())

    def test_pinned_successor_executes_generated_command_with_predecessor(self):
        receipt,capsule=self.predecessor()
        folder=self.root/'prepared'
        result=prepare(self.units[1]['id'],folder,predecessor_receipt=receipt,capsule=capsule,controller=self.controller)
        code=''.join(read(folder/'notebook.ipynb')['cells'][0]['source'])
        # Execute the generated dispatch body against a fake supervised child.
        # This catches argv/path omissions; no policy/GPU/provider is invoked.
        start=code.index(" unit_path=root/'UNIT.json'")
        body=textwrap.dedent(code[start:code.index('\nfinally:',start)])
        body=body.replace("'/kaggle/input'",'str(input_root)')
        root=self.root/'runtime';root.mkdir();calls=[]
        def supervise(argv,child,**kwargs):
            if child.name=='input-verification':
                from research.b1_exposure_screen_20261025.supervisor import supervise as real_supervise
                # Real locked-runtime import and full predecessor readback, no model construction.
                argv[0]=sys.executable
                return real_supervise(argv,child,cwd=ROOT,
                    env=dict(os.environ,PYTHONPATH=str(ROOT)),seconds=10,grace=1)
            calls.append((argv,kwargs))
            if child.name=='child':
                (child/'result').mkdir(parents=True)
                (child/'result/TERMINAL.json').write_text(json.dumps({'status':'UNIT_LOCAL_COMPLETE_PENDING_PROVIDER'}))
            return {'returncode':0,'timed_out':False}
        namespace=dict(Path=Path,json=json,SEGMENT_UNIT=self.units[1],
            SEGMENT_RUNTIME_REVISION=self.revision,PREDECESSOR_PIN=result['predecessor'],
            input_root=receipt.parent,root=root,started=0,time=SimpleNamespace(monotonic=lambda:1),
            python='python',dataset=self.root/'dataset',base=self.root,env={},supervise=supervise,
            archive_closed=lambda *unused:{'fixture':True})
        exec(compile(body,'generated-dispatch','exec'),namespace)
        argv,kwargs=calls[0]
        self.assertIn('--predecessor',argv)
        previous=read(argv[argv.index('--predecessor')+1])
        self.assertEqual(previous['source_acceptance_sha256'],sha(receipt))
        self.assertEqual(previous['capsule_sha256'],sha(capsule))
        self.assertEqual(kwargs['seconds'],1800)
        self.assertEqual(kwargs['grace'],30)
        self.assertEqual(calls[1][1]['seconds'],90)
        self.assertEqual(calls[1][1]['grace'],30)

    def test_tampering_and_other_model_fail_before_construction(self):
        receipt,capsule=self.predecessor()
        result=prepare(self.units[1]['id'],self.root/'prepared',predecessor_receipt=receipt,capsule=capsule,controller=self.controller)
        wrong=copy.deepcopy(self.units[1]);wrong['model']=self.units[12]['model']
        with self.assertRaises(ValueError):bind(receipt,capsule,wrong,self.revision)
        capsule.write_bytes(b'changed')
        with self.assertRaises(ValueError):resolve(receipt.parent,self.units[1],self.revision,result['predecessor'])

    def test_fresh_warmstart_and_output_overwrite_rejected(self):
        receipt,capsule=self.predecessor()
        with self.assertRaises(ValueError):
            prepare(self.units[0]['id'],self.root/'fresh',predecessor_receipt=receipt,capsule=capsule)
        prepare(self.units[0]['id'],self.root/'fresh')
        with self.assertRaises(FileExistsError):prepare(self.units[0]['id'],self.root/'fresh')

    def test_envelopes_leave_archive_and_release_reserve(self):
        self.assertEqual(sum(TIMING[k] for k in ('setup_seconds','child_seconds',
            'child_grace_seconds','archive_seconds','release_seconds')),TIMING['provider_seconds'])
        self.assertLess(TIMING['save_reserve_seconds'],TIMING['child_seconds'])

    def test_valid_looking_receipt_must_match_committed_audit(self):
        receipt,capsule=self.predecessor()
        value=read(receipt);value['provider']['version']=2
        receipt.write_text(json.dumps(value))
        with self.assertRaisesRegex(ValueError,'controller-committed'):
            prepare(self.units[1]['id'],self.root/'rejected',predecessor_receipt=receipt,
                    capsule=capsule,controller=self.controller)
        self.assertFalse((self.root/'rejected').exists())

    def test_generated_setup_and_archive_run_real_owned_subprocesses(self):
        from research.b1_exposure_screen_20261025.supervisor import supervise
        folder=self.root/'prepared'
        prepare(self.units[0]['id'],folder)
        code=''.join(read(folder/'notebook.ipynb')['cells'][0]['source'])
        base=self.root/'fixture-source'
        package=base/'research/kaggle_adapter_20261024'
        package.mkdir(parents=True)
        (base/'research/__init__.py').write_text('')
        (package/'__init__.py').write_text('')
        (package/'environment.py').write_text(
            'import sys\ndef prepare(*args):\n return sys.executable\n')
        root=self.root/'runtime';root.mkdir()
        namespace=dict(Path=Path,json=json,os=os,sys=sys,time=time,
            started=time.monotonic(),root=root,base=base,runtime=self.root/'environment',
            candidates=[self.root/'fixture.tar'],SPEC={},supervise=supervise)
        start=code.index(' setup_limit=')
        end=code.index(" python=Path((root/'PYTHON.txt').read_text())",start)
        end=code.index('\n',end)
        exec(compile(textwrap.dedent(code[start:end]),'generated-setup','exec'),namespace)
        self.assertEqual(namespace['python'],Path(sys.executable))
        self.assertEqual(read(root/'setup/CHILD_EXIT.json')['returncode'],0)
        child=root/'child';child.mkdir()
        (child/'CHILD_EXIT.json').write_text('{"returncode":0}')
        (child/'fixture.txt').write_text('local archive fixture, not model evidence')
        namespace.update(child=child,base=ROOT,env=dict(os.environ,PYTHONPATH=str(ROOT)))
        start=code.index(' archive_code=')
        end=code.index(" assert time.monotonic()-started < 2370",start)
        exec(compile(textwrap.dedent(code[start:end]),'generated-archive','exec'),namespace)
        archive=read(root/'ARCHIVE.json')
        self.assertEqual(archive['sha256'],sha(root/'RESULTS.tar'))
        self.assertIn('fixture.txt',archive['members'])
        self.assertEqual(read(root/'archive-operation/CHILD_EXIT.json')['returncode'],0)


if __name__=='__main__':unittest.main()
