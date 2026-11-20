import copy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock,patch
from . import root


class TestRecovery(unittest.TestCase):
    def test_only_kernel_metadata_changed(self):
        before=dict(metadata={},cells=[dict(source=['print(1)\n'],outputs=[])],nbformat=4)
        snapshot=copy.deepcopy(before);after=root.repair(before)
        self.assertEqual(before,snapshot)
        self.assertEqual(after['metadata'].pop('kernelspec'),root.KERNELSPEC)
        self.assertEqual(after,before)

    def test_old_window_cannot_fit_original_budget(self):
        plan=root.budget(1793183364.9773831)
        self.assertLess(plan['predecessor']['original_remaining_seconds'],2400)
        self.assertEqual(plan['predecessor']['original_deadline_epoch'],root.OLD_START+2400)
        self.assertEqual(plan['recovery']['total_seconds'],2400)
        self.assertEqual(plan['cumulative_declared_host_caps_seconds'],4800)
        self.assertFalse(plan['predecessor']['isolated_session_billing_claimed'])
        self.assertEqual(root.budget(root.OLD_START+3000)['predecessor']['original_remaining_seconds'],0)

    def test_recovery_replay_refused_before_provider(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as name:
            base=Path(name);(base/'submission').mkdir();api=Mock()
            with patch.object(root,'BASE',base):
                with self.assertRaises(FileExistsError):root.submit(api)
            self.assertEqual(api.mock_calls,[])

    def test_fields_only_original_input_versions_and_matching_title(self):
        before=dict(metadata={},cells=[dict(source=['print(1)\n'],outputs=[])],nbformat=4)
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as name:
            base=Path(name);root.old.save(base/'notebook.ipynb',root.repair(before))
            plan=root.budget(1793183364.9773831)
            plan.update(notebook_sha256=root.old.sha(base/'notebook.ipynb'),original_notebook_sha256='fixture',
                actual_result036_sha256=root.RESULT_SHA,datasets=[root.old.INPUT+'/1',root.old.ACCESS+'/1',root.old.ENVIRONMENT])
            root.old.save(base/'PLAN.json',plan)
            real_sha=root.old.sha
            def sha(path):return 'fixture' if Path(path).as_posix().endswith('rendered/act019_cloud026.ipynb') else real_sha(path)
            with patch.object(root,'BASE',base),patch.object(root,'predecessor',return_value=before),patch.object(root.old,'sha',side_effect=sha):
                fields=root.fields()
                self.assertEqual(fields['slug'].split('/')[1],fields['new_title'])
                self.assertEqual(fields['session_timeout_seconds'],2400)
                self.assertEqual(fields['dataset_data_sources'],plan['datasets'])
                tampered=root.old.read(base/'notebook.ipynb');tampered['cells'][0]['source']=['changed']
                (base/'notebook.ipynb').write_text(__import__('json').dumps(tampered))
                with self.assertRaises(ValueError):root.fields()


if __name__=='__main__':unittest.main()
