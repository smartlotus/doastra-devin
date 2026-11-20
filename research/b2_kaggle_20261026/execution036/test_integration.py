"""Only new Root integration seams; no authentication or old science replay."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

spec = importlib.util.spec_from_file_location('root036', Path(__file__).with_name('root_actions.py'))
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)


class Integration(unittest.TestCase):
    def test_actual_legacy_interfaces_route_to_same_prepare(self):
        prior, actions, assembly, stop = m.interfaces()
        self.assertIs(actions.prepare, prior)
        self.assertIs(assembly.actions(), actions)
        self.assertEqual(prior.OUT, m.OUT)
        self.assertEqual(stop.REF, 'lotus30/b2-hold-eight-attempts011')

    def test_actual_windows_partial_stage_has_portable_stop_scope(self):
        prior, _, _, stop = m.interfaces()
        intent = prior.read(m.ROOT/'reports/b2_kaggle_20261026/runtime024/final001/INTENT.json')
        digest = prior.sha(m.HERE.parent/'runtime024/remote_stop.py')
        result = stop.binding(intent,digest)
        self.assertEqual(result['action'],'STOP')
        adopted = m.check(m.OUT/'final001')
        self.assertEqual(adopted['notebook_sha256'],prior.sha(m.ROOT/'reports/b2_kaggle_20261026/runtime024/final001/notebook.ipynb'))

    def test_clock_claim_prevents_second_save_even_after_failure(self):
        m.OUT.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=m.OUT) as tmp:
            class Actions:
                calls = 0
                def submit_once(self, api, base):
                    self.calls += 1
                    raise TimeoutError('Synthetic unknown')
            actions = Actions()
            with patch.object(m, 'check'), patch.object(m, 'interfaces', return_value=(None,actions,None,None)):
                with self.assertRaises(TimeoutError): m.submit(None,tmp)
                with self.assertRaises(FileExistsError): m.submit(None,tmp)
            self.assertEqual(actions.calls, 1)
            clock=json.loads((Path(tmp)/'DISPATCH_CLOCK036.json').read_text())
            self.assertEqual(clock['hard_deadline_epoch']-clock['started_epoch'],2400)

    def test_new_observer_exact_version_collection_not_release(self):
        m.OUT.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=m.OUT) as tmp:
            base=Path(tmp); (base/'lifecycle').mkdir()
            m.write(base/'lifecycle/SUBMISSION.json',dict(ref='lotus30/b2-hold-eight-attempts011',version=3,kernel_id=99))
            m.write(base/'DISPATCH_CLOCK036.json',dict(started_epoch=0,hard_deadline_epoch=2400,provider_seconds=2400))
            class Provider:
                def status(self,binding,deadline):
                    self.exact=binding['submission_id']+'/'+binding['submission_version']
                    return dict(queried_ref=self.exact,response=dict(status='complete'))
                def outputs(self,binding,destination,deadline):
                    destination.mkdir(); (destination/'SYNTHETIC_ONLY').write_text('fixture')
                    return {'status':'fixture'}
            provider=Provider()
            with patch.object(m,'check'):
                result=m.observe(base,'unused','unused',provider=provider,clock=lambda:10)
            self.assertTrue(provider.exact.endswith('/3'))
            self.assertEqual(result['status'],'TERMINAL_OUTPUT_RETRIEVED_NOT_ACCEPTED')
            self.assertFalse(result['resource_release_verified'])
            self.assertTrue((base/'observation036/DOWNLOAD.json').is_file())

    def test_expired_original_clock_never_calls_provider(self):
        m.OUT.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=m.OUT) as tmp:
            base=Path(tmp); (base/'lifecycle').mkdir()
            m.write(base/'lifecycle/SUBMISSION.json',dict(ref='lotus30/b2-hold-eight-attempts011',version=1,kernel_id=99))
            m.write(base/'DISPATCH_CLOCK036.json',dict(started_epoch=0,hard_deadline_epoch=2400,provider_seconds=2400))
            with patch.object(m,'check'):
                result=m.observe(base,'unused','unused',provider=object(),clock=lambda:2400)
            self.assertEqual(result['status'],'UNKNOWN')


if __name__ == '__main__': unittest.main()
