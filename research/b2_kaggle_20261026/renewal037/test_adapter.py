"""New renewal seams only. Synthetic tokens/providers, no credentials or network."""
import copy
import importlib.util
import json
from pathlib import Path
import tempfile
import sys
import inspect
from types import SimpleNamespace
import unittest
from unittest.mock import patch

spec=importlib.util.spec_from_file_location('b2_renewal037',Path(__file__).with_name('adapter.py'))
m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m)


class Tests(unittest.TestCase):
    def test_prior_lineage_lifecycle_blocks_renewal(self):
        m.OUT.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(prefix='synthetic_',dir=m.OUT) as d:
            root=Path(d)
            (root/'reports/b2_kaggle_20261026/continuation012/final001/lifecycle').mkdir(parents=True)
            with patch.object(m,'ROOT',root),patch.object(m,'OLD',root/'old'),patch.object(m,'OUT',root/'out'):
                with self.assertRaisesRegex(ValueError,'EXISTING_SAVE_SCOPE'): m.no_save()

    def fixture(self,root):
        base=root/'base'; base.mkdir(); (base/'lifecycle').mkdir()
        _,(prior,_,_,_)=m.original(); builder=prior.consume.load_frozen_builder()
        intent=prior.read(m.OLD/'INTENT.json'); intent['nonce']='a'*32
        intent['namespace_parent_id']='SYNTHETIC_ONLY'
        m.write(base/'INTENT.json',intent)
        mounts={k:'/kaggle/input/synthetic/'+k for k in ('bundle','intent','old_bundle','transport','bootstrap')}
        mounts['bootstrap_sha256']='c'*64
        builder.notebook(base/'INTENT.json',mounts,base/'notebook.ipynb')
        submission=dict(kernel_id=123,version=1,ref=m.REF)
        m.write(base/'lifecycle/SUBMISSION.json',submission)
        m.write(base/'lifecycle/INTENT.json',dict(notebook_sha256=m.sha(base/'notebook.ipynb'),budget_seconds=2400))
        (base/'lifecycle/BINDING_INTENT.json').write_text(json.dumps(intent,sort_keys=True,separators=(',',':')))
        m.write(base/'DISPATCH_CLOCK036.json',dict(started_epoch=1000,hard_deadline_epoch=3400,provider_seconds=2400))
        receipt=dict(ref=m.ACCESS+'/2',version=2,private=True,full_byte_readback_verified=True,
            expires_at_epoch=4500,files={'access.json':dict(bytes=10,sha256='c'*64)})
        m.write(base/'synthetic_readback.json',receipt)
        m.write(base/'BOOTSTRAP_BINDING.json',dict(readback_receipt=str(base/'synthetic_readback.json')))
        view=dict(metadata=dict(id=123,currentVersionNumber=1,ref=m.REF,isPrivate=True,enableGpu=False,enableTpu=False),
            blob=dict(source=(base/'notebook.ipynb').read_text()))
        snapshot=dict(before=view,after=copy.deepcopy(view),status=dict(status='RUNNING'))
        commitments=dict(authority=m.AUTHORITY,owner=intent['launch_config']['owner'],ref=m.REF,
            kernel_id=123,version=1,cpu_render_exclusive=True,root_output_collection_committed=True,native_eight_attempts_authorized=True)
        probe=dict(observed_epoch=1010,intent_sha256=builder.binding.digest(intent),
            receipt=dict(line='b2',parent_id='SYNTHETIC_ONLY',tier='PROVIDER_API_FULL_BYTE_SHA256_READBACK',file_id='SYNTHETIC_ONLY'))
        return base,snapshot,commitments,probe

    def test_actual_projection_original_validation_and_source_drift(self):
        m.OUT.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(prefix='synthetic_',dir=m.OUT) as d:
            root=Path(d); base,snapshot,commitments,probe=self.fixture(root)
            with patch.object(m,'check'):
                result=m.receipts_from_actual(base,snapshot,commitments,probe,root/'accepted',now=1020)
                self.assertIn('VALIDATED_NOT_PUBLISHED',result['status'])
                snapshot['after']['metadata']['currentVersionNumber']=2
                with self.assertRaisesRegex(ValueError,'ACTUAL_CPU_PRIVATE_PROVIDER_SOURCE'):
                    m.receipts_from_actual(base,snapshot,commitments,probe,root/'rejected',now=1020)

    def test_unbound_root_commitment_and_foreign_probe_rejected(self):
        with tempfile.TemporaryDirectory(prefix='synthetic_',dir=m.OUT) as d:
            root=Path(d); base,snapshot,commitments,probe=self.fixture(root)
            with patch.object(m,'check'):
                wrong=dict(commitments,cpu_render_exclusive=False)
                with self.assertRaisesRegex(ValueError,'EXPLICIT_EXACT_ROOT'):
                    m.receipts_from_actual(base,snapshot,wrong,probe,root/'bad1',now=1020)
                probe['receipt']['line']='can'
                with self.assertRaisesRegex(ValueError,'ACTUAL_SAME_B2'):
                    m.receipts_from_actual(base,snapshot,commitments,probe,root/'bad2',now=1020)

    def test_original_2040_margin_not_renewed(self):
        with tempfile.TemporaryDirectory(prefix='synthetic_',dir=m.OUT) as d:
            root=Path(d); base,snapshot,commitments,probe=self.fixture(root)
            with patch.object(m,'check'):
                with self.assertRaisesRegex(ValueError,'INSUFFICIENT_EIGHT'):
                    m.receipts_from_actual(base,snapshot,commitments,probe,root/'late',now=1361)

    def test_version_unknown_is_not_repeated(self):
        import contextlib
        from research.b1_remaining_kaggle_20261025 import dataset_transport
        with tempfile.TemporaryDirectory(prefix='synthetic_',dir=m.OUT) as d:
            root=Path(d); access=root/'SYNTHETIC_TOKEN'; access.write_bytes(b'not-a-credential')
            def directory(path):
                Path(path).mkdir(parents=True,exist_ok=False); return Path(path)
            module=SimpleNamespace(payload=lambda *a:(access,m.sha(access),9999999999),protected_new=directory,
                validate_upload=lambda *a:None,write_bytes=lambda p,b:p.write_bytes(b),quiet=contextlib.nullcontext)
            class API:
                MAX_UPLOAD_RESUME_ATTEMPTS=5
                calls=0
                def with_retry(self,func,*a,**kw): return func
                def dataset_create_version(self,*a,**kw):
                    self.calls+=1
                    self.kw=kw
                    raise TimeoutError('synthetic unknown')
            api=API()
            with patch.object(m,'STATE',root/'operation'),patch.object(m,'producer',return_value=module),\
                 patch.object(m,'no_save'),patch.object(m,'predecessor'),patch.object(m,'source_proof'),\
                 patch.object(dataset_transport,'metadata',return_value=dict(private=True,version=1)):
                with self.assertRaises(TimeoutError): m.create_version_once(api,access)
                with self.assertRaises(FileExistsError): m.create_version_once(api,access)
            self.assertEqual(api.calls,1); self.assertFalse(api.kw['delete_old_versions'])
            self.assertTrue((root/'operation/UNKNOWN.json').is_file())

    def test_prepare_reuses_actual_source_bytes_not_new_source_version(self):
        # Actual public source/no access bytes; synthetic v2 public receipt only.
        _,(_,actions,_,_)=m.original(); old=actions.check(m.OLD)
        proof=dict(files=old['files'],ref=m.REF+'-input/1',synthetic=True)
        with tempfile.TemporaryDirectory(prefix='synthetic_',dir=m.OUT) as d:
            root=Path(d); state=root/'synthetic_state'; state.mkdir()
            m.write(state/'READBACK.json',dict(ref=m.ACCESS+'/2',version=2,private=True,
                full_byte_readback_verified=True,expires_at_epoch=9999999999,
                files={'access.json':dict(bytes=10,sha256='d'*64)}))
            with patch.object(m,'OUT',root),patch.object(m,'STATE',state),patch.object(m,'no_save'),\
                 patch.object(m,'predecessor'),patch.object(m,'source_proof',return_value=(copy.deepcopy(old),proof)):
                result=m.prepare()
            self.assertEqual(result['files'],old['files'])
            self.assertEqual(result['dataset_refs'][-1],m.ACCESS+'/2')
            self.assertEqual(m.sha(root/'final001/INTENT.json'),m.sha(m.OLD/'INTENT.json'))
            self.assertNotEqual(result['notebook_sha256'],old['notebook_sha256'])
            self.assertEqual(m.sha(root/'final001/input/remote_stop024.py'),m.sha(m.OLD/'input/remote_stop024.py'))
            self.assertEqual(m.read(root/'final001/notebook.ipynb')['metadata']['kernelspec'],
                dict(name='python3',display_name='Python 3',language='python'))

    def test_actual_sdk_snapshot_serialization_matches_original_validator(self):
        # Use installed SDK objects, not hand-written camelCase serialization.
        sdk=m.ROOT/'.runtime/kaggle_adapter_20261024/venv/Lib/site-packages'
        sys.path.append(str(sdk))
        try:
            from kagglesdk.kernels.types.kernels_api_service import (ApiGetKernelResponse,
                ApiKernelMetadata,ApiKernelBlob,ApiGetKernelSessionStatusResponse,KernelWorkerStatus)
            from research.b1_remaining_kaggle_20261025 import provider_snapshot
            with tempfile.TemporaryDirectory(prefix='synthetic_',dir=m.OUT) as d:
                root=Path(d); base,_,commitments,probe=self.fixture(root)
                response=ApiGetKernelResponse(); response.metadata=ApiKernelMetadata()
                response.metadata.id=123; response.metadata.ref=m.REF
                response.metadata.is_private=True; response.metadata.current_version_number=1
                response.blob=ApiKernelBlob(); response.blob.source=(base/'notebook.ipynb').read_text()
                status=ApiGetKernelSessionStatusResponse(); status.status=KernelWorkerStatus.RUNNING
                fake_account=SimpleNamespace(authenticated_api=lambda:object())
                with patch.dict(sys.modules,{'research.kaggle_adapter_20261024.account':fake_account}),\
                     patch.object(provider_snapshot,'sdk_read',side_effect=[response,status,response]):
                    observed=provider_snapshot.snapshot(m.REF)
                self.assertEqual(observed['status'],{'status':'RUNNING'})
                with patch.object(m,'check'):
                    result=m.receipts_from_actual(base,observed,commitments,probe,root/'bound',now=1020)
                self.assertIn('VALIDATED',result['status'])
        finally:
            sys.path.remove(str(sdk))

    def test_actual_windows_shortauth_bridge_interfaces_without_auth(self):
        from research.act_time_kaggle_20261026.revision005.windows_store_bridge import windows_transport
        transport=windows_transport()
        auth=transport.ShortAuth(m.OUT/'NONEXISTENT_SYNTHETIC_TOKEN')
        sentinel=object(); api=transport.DriveAPI(auth,session=sentinel)
        self.assertIs(api.auth,auth); self.assertIs(api.session,sentinel)
        inspect.signature(transport.Store).bind(api)
        self.assertEqual(auth.path,m.OUT/'NONEXISTENT_SYNTHETIC_TOKEN')


if __name__=='__main__': unittest.main(verbosity=2)
