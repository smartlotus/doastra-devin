from pathlib import Path
import json
import os
import tempfile
import time
import unittest
from unittest.mock import Mock,patch
from .runtime import bootstrap,connect,prepare_child,sha

ROOT=Path(__file__).resolve().parents[2]


class BootstrapTests(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory(dir=ROOT/'.runtime');self.addCleanup(tmp.cleanup)
        self.base=Path(tmp.name);(self.base/'private').mkdir()

    def test_host_index_mismatch_never_opens_provider(self):
        index=self.base/'index.json';index.write_text('{}')
        with patch('research.b1_formal30_20261024.runtime.connect') as provider:
            with self.assertRaisesRegex(ValueError,'Host-bound'):bootstrap(self.base,index,'0'*64)
            provider.assert_not_called()

    def test_member_tampering_never_opens_provider(self):
        member=self.base/'worker.py';member.write_bytes(b'original')
        index=self.base/'index.json';index.write_text(json.dumps(dict(status='SOURCE_ONLY_NOT_ADMITTED',
            sources={'worker.py':dict(size_bytes=8,sha256=sha(member))})))
        expected=sha(index);member.write_bytes(b'modified')
        with patch('research.b1_formal30_20261024.runtime.connect') as provider:
            with self.assertRaisesRegex(ValueError,'Cold source'):bootstrap(self.base,index,expected)
            provider.assert_not_called()

    def test_unresolved_history_rejected_before_namespace_provider_get(self):
        folder=ROOT/'reports/branch1_fresh120_prepare_20261023/candidate_r3'
        names=('protocol','boundary','boundary_adapter','credential_lifetime','data_lifetime','io_common','drive_transport')
        binding=dict(task_id='fixture',owner_thread='fixture',module_directory=folder.relative_to(ROOT).as_posix(),
            source_sha256={n+'.py':sha(folder/(n+'.py')) for n in names},
            namespace_path=(folder/'NAMESPACE.json').relative_to(ROOT).as_posix(),
            namespace_sha256=sha(folder/'NAMESPACE.json'),complete_operation_seconds=300)
        (self.base/'JOB_CONFIG.json').write_text(json.dumps(dict(task_id='fixture',owner_thread='fixture',endpoint='fixture')))
        (self.base/'private/access.json').write_text(json.dumps(dict(access_token='fixture',expires_at_epoch=time.time()+3600,scopes=[])))
        (self.base/'private/T1_CLAIM_data_renew_001.json').write_text('{}')
        import sys,importlib
        sys.path.insert(0,str(folder))
        try:io=importlib.import_module('io_common')
        finally:sys.path.remove(str(folder))
        with patch.dict(os.environ,B1_EXCHANGE_BASE=str(self.base)),patch.object(io,'Objects') as provider:
            with self.assertRaisesRegex(ValueError,'without original queue'):connect(ROOT,binding)
            provider.assert_not_called()

    def test_parent_refreshes_child_exchange_before_next_access_reserve(self):
        boundary=Mock();events=[]
        boundary.ensure.side_effect=lambda:events.append('reserve')
        with patch('research.b1_formal30_20261024.runtime.restore_exchange',side_effect=lambda value:events.append('history')):
            prepare_child(boundary)
        self.assertEqual(events,['history','reserve'])
