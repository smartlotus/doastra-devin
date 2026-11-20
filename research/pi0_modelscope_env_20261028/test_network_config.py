import importlib.util
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
from urllib.parse import urlsplit

from research.pi0_modelscope_env_20261028 import resumable_download as d

HERE = Path(__file__).with_name('network_config_20261029_r2.json')


def load_probe():
    where = str(Path(__file__).parent)
    if where not in sys.path:
        sys.path.insert(0, where)
    spec = importlib.util.spec_from_file_location(
        'network_probe_cfg', Path(__file__).with_name('network_probe.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class NetworkConfigTests(unittest.TestCase):
    def setUp(self):
        self.config = json.loads(HERE.read_text(encoding='utf-8'))
        self.probe = load_probe()

    def test_default_sources_equal_checked_in_config(self):
        fields = ('name', 'url', 'required', 'kind', 'expected_size')
        defaults = [{k: s[k] for k in fields if k in s} for s in self.probe.DEFAULT_SOURCES]
        configured = [{k: s[k] for k in fields if k in s} for s in self.config]
        self.assertEqual(defaults, configured)

    def test_every_required_artifact_has_exact_size(self):
        self.assertLessEqual(len(self.config), 8)
        artifacts = [s for s in self.config if s.get('kind') == 'artifact']
        self.assertTrue(any(s.get('required') for s in artifacts))
        for source in artifacts:
            self.assertIs(type(source.get('expected_size')), int)
            self.assertGreater(source['expected_size'], 0)
            self.assertNotIn('latest', source['url'].lower())

    def test_pinned_base_weight_is_admitted(self):
        weights = [s for s in self.config if s['name'] == 'modelscope_weight_artifact']
        self.assertEqual(len(weights), 1)
        weight = weights[0]
        self.assertTrue(weight['required'])
        self.assertEqual(weight['expected_size'], d.PI0_BASE_SIZE)
        self.assertIn(d.PI0_BASE_REVISION, weight['url'])
        self.assertEqual(weight['url'].split('/resolve/')[1].split('/')[0], d.PI0_BASE_REVISION)
        with patch.object(d, 'download', return_value={}) as fetch:
            d.download_pi0_base(weight['url'], 'fixture')
            self.assertEqual(fetch.call_args.kwargs['expected_size'], d.PI0_BASE_SIZE)
            self.assertEqual(fetch.call_args.kwargs['expected_sha256'], d.PI0_BASE_SHA256)

    def test_hf_revision_is_provenance_only(self):
        self.assertEqual(d.PI0_BASE_HF_REVISION, '6e245399ad403ccf02b8112b73cfdc2633068f38')
        diagnostics = [s for s in self.config if 'huggingface.co' in s['url']]
        self.assertEqual(len(diagnostics), 1)
        self.assertFalse(diagnostics[0].get('required', True))
        self.assertIn(d.PI0_BASE_HF_REVISION, diagnostics[0]['url'])
        self.assertNotIn(d.PI0_BASE_REVISION, json.dumps(diagnostics))

    def test_probed_hosts_cover_reviewed_wheel_hosts(self):
        report = json.loads((Path(__file__).parents[2] / 'reports/pi0_modelscope_amd_20261028'
                             / 'LINUX_REMOTE_WHEELS_001.json').read_text(encoding='utf-8'))
        rows = report['install']
        self.assertEqual(len(rows), 100)
        wheel_hosts = {urlsplit(row['download_info']['url']).hostname for row in rows}
        probed_hosts = {urlsplit(s['url']).hostname for s in self.config if s.get('kind') == 'artifact'}
        self.assertLessEqual(wheel_hosts, probed_hosts)
        fixture = next(s for s in self.config if s['name'] == 'pypi_absl_artifact')
        row = next(r for r in rows if r['metadata']['name'] == 'absl-py')
        self.assertEqual(fixture['url'], row['download_info']['url'])
        self.assertEqual(fixture['expected_size'], row['download_info']['size'])
        self.assertEqual(row['download_info']['archive_info']['hashes']['sha256'],
                         '721200f2f0e9960f2ca9dc3a2a706b201f5f75d812c158f059cbbe29eeafbdb8')


if __name__ == '__main__':
    unittest.main()
