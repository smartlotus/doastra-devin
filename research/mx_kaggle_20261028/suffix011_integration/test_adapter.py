"""CPU fixtures explicitly do not establish provider/native/preparation acceptance."""
from contextlib import nullcontext
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import time
import unittest
from unittest.mock import patch

from . import adapter as a

ROOT = Path(__file__).resolve().parents[3]
REPORT = ROOT / 'reports/project_status_20261028/mx_suffix011_integration'
ORIGINAL = ROOT / '.runtime/mx_suffix010_continuation_20261027/prepare001/build001'


class Tests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=REPORT)
        self.base = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def fixture(self):
        """Real installer/materializer + deliberately tiny non-model capsules."""
        bundle = self.base / 'bundle'
        shutil.copytree(ORIGINAL / 'bundle', bundle)
        index = a.read(bundle / 'PREPARATION_INDEX.json')
        for arm in ('C0', 'C1'):
            payload = ('fixture-' + arm).encode()
            ref = index['checkpoint_assets'][arm]
            ref.update(bytes=len(payload), sha256=hashlib.sha256(payload).hexdigest())
            final = a.read(bundle / 'original_training' / arm / 'FINAL.json')
            final['provider'].update(bytes=ref['bytes'], sha256=ref['sha256'])
            (bundle / 'original_training' / arm / 'FINAL.json').write_text(json.dumps(final))
        (bundle / 'PREPARATION_INDEX.json').write_text(json.dumps(index))
        inventory = {p.relative_to(bundle).as_posix(): dict(bytes=p.stat().st_size, sha256=a.sha(p))
                     for p in bundle.rglob('*') if p.is_file() and p.name != 'FILES.json'}
        (bundle / 'FILES.json').write_text(json.dumps(inventory))
        prep = self.base / 'preparation'
        package = prep / 'package'
        package.mkdir(parents=True)
        (prep / 'control').mkdir()
        prepared = dict(package=str(package), environment_plan_sha256=index['environment_plan']['sha256'], fixture_only=True)
        execution = dict(status='PREPARATION_EXITED', returncode=0, group_closed=True, fixture_only=True)
        a.write(prep / 'PREPARED_INPUTS.json', prepared)
        a.write(prep / 'control/EXIT.json', execution)
        a.write(prep / 'control/GROUP_CLOSED.json', dict(live_group_members=[], fixture_only=True))
        a.write(prep / 'CLOUD_PREPARATION_FINAL.json', dict(status='MX_CLOUD_INPUTS_PREPARED',
                                                         prepared=prepared, execution=execution, fixture_only=True))
        slot = self.base / 'slot.json'
        a.write(slot, dict(expires_at_epoch=time.time() + 1000, access_token='fixture-never-network'))
        transport = self.base / 'fixture_transport.py'
        transport.write_text("class ShortAuth:\n def __init__(self, path): pass\n"
                             "class DriveAPI:\n def __init__(self, auth): pass\n"
                             " def verify_bytes(self, fid, digest, size, output):\n"
                             "  raw = b'fixture-C0' if fid == '1Tv0zpes5EGJGcpsBiIVw2Td7qovZFTeV' else b'fixture-C1'\n"
                             "  output.write(raw)\n  return len(raw)\n")
        cfg = dict(schema='mx.suffix011.stage001', automatic_replay=False, bundle=str(bundle),
                   preparation=str(prep), restore_root=str(self.base / 'restore'),
                   training=str(self.base / 'training'), output=str(self.base / 'stage'),
                   transport_path=str(transport), slot=a.ref(slot), restore_seconds=180)
        config = self.base / 'STAGE.json'
        a.write(config, cfg)
        return config, cfg, a.sha(bundle / 'FILES.json'), a.sha(transport)

    def staged(self):
        config, cfg, manifest, transport = self.fixture()
        with patch.object(a, 'MANIFEST_SHA', manifest), patch.object(a, 'TRANSPORT_SHA', transport), \
             patch.object(a, 'deadline', lambda seconds: nullcontext()), \
             patch.object(shutil, 'disk_usage', return_value=shutil._ntuple_diskusage(20 << 30, 1 << 30, 19 << 30)):
            result = a.stage(config, a.sha(config))
        return result, config, cfg

    def test_actual_existing_package_extraction_and_exact_manifest(self):
        index = a.unpack(ORIGINAL / 'MX_SUFFIX010_PREPARATION.tar.gz', self.base / 'real_bundle')
        self.assertEqual(18, len(index['prospective_units']))
        self.assertEqual(6, len(index['completed_units']))
        self.assertEqual(5287.942817069, index['inherited_elapsed_upper_s'])
        self.assertFalse(index['original009_ledger_restored'])
        self.assertEqual(a.BUILDER_SHA, a.sha(Path(a.__file__).with_name('offline_builder.py')))
        with self.assertRaises(FileExistsError):
            a.unpack(ORIGINAL / 'MX_SUFFIX010_PREPARATION.tar.gz', self.base / 'real_bundle')
        (self.base / 'real_bundle/prefix/extra').write_text('drift')
        with self.assertRaises(ValueError):
            a.verify_bundle(self.base / 'real_bundle')

    def test_real_installer_materializer_bridge_under_tiny_cpu_fixture(self):
        result, config, cfg = self.staged()
        self.assertEqual('STAGED_FOR_ROOT_FREEZE_NOT_RUNTIME_ADMITTED', result['status'])
        self.assertEqual(18, len(result['units']))
        self.assertEqual(6, len(result['completed_units']))
        self.assertEqual(0, result['new_optimizer_updates'])
        self.assertEqual(5287.942817069, result['inherited_elapsed_upper_s'])
        for arm in ('C0', 'C1'):
            final = a.read(result['training_finals'][arm]['path'])
            self.assertEqual(250, final['step'])
            self.assertEqual(250, final['counts']['optimizer_returned'])
            self.assertEqual(a.sha(final['checkpoint']), final['provider']['sha256'])
        self.assertFalse((Path(cfg['training']) / 'native_ledger').exists())
        with self.assertRaises((ValueError, FileExistsError)):
            a.stage(config, a.sha(config))

    def test_wrong_stage_digest_and_expired_slot_do_not_touch_preparation(self):
        config, cfg, manifest, transport = self.fixture()
        with self.assertRaises(ValueError):
            a.stage(config, '0' * 64)
        a.read(cfg['slot']['path'])
        Path(cfg['slot']['path']).write_text(json.dumps(dict(expires_at_epoch=time.time() - 1)))
        cfg['slot'] = a.ref(cfg['slot']['path'])
        config.write_text(json.dumps(cfg))
        with patch.object(a, 'MANIFEST_SHA', manifest), self.assertRaises(ValueError):
            a.stage(config, a.sha(config))
        self.assertFalse((Path(cfg['preparation']) / 'SUFFIX_SOURCE_ADDITION.json').exists())

    def test_restore_refuses_same_identity_and_independent_hash_mismatch(self):
        class API:
            def verify_bytes(self, fid, digest, size, output):
                output.write(b'wrong')
                return size
        assets = {arm: dict(file_id=arm, generation=arm, bytes=5,
                           sha256=hashlib.sha256(b'right').hexdigest()) for arm in ('C0', 'C1')}
        target = self.base / 'restore'
        with self.assertRaises(ValueError):
            a.restore(API(), assets, target)
        self.assertTrue((target / 'C0.checkpoint').exists())
        self.assertFalse((target / 'C1.checkpoint').exists())
        self.assertFalse((target / 'RESTORE.json').exists())
        with self.assertRaises(FileExistsError):
            a.restore(API(), assets, target)

    def fields(self, staged):
        assessment = a.read(staged['assessment']['path'])
        proposal = dict(endpoint='fixture/mx011@fresh-nonce', contract_sha256=assessment['contract_sha256'],
            raw_ledger_gap_preserved=True, units=assessment['prospective_units'],
            new_native_caps=assessment['native_residual_derived'],
            inherited_native_charged_derived=assessment['native_charged_derived'],
            inherited_elapsed_upper_s=assessment['conservative_cumulative_eval_elapsed_upper_s'], wall_seconds=4800)
        run = str(self.base / 'run')
        return dict(proposal=proposal, job=dict(package_root=staged['source_root'], run_root=run,
            endpoint=proposal['endpoint'], contract_sha256=assessment['contract_sha256'], worst_case_safe_boundary_seconds=180),
            supervisor=dict(run_root=run, publication_root=str(self.base / 'publication'),
            boot_id='fixture-boot', logical_base='/fixture-mx011', wall_seconds=5440,
            publication_seconds=600, stop_grace_seconds=180, close_grace_seconds=30))

    def test_freeze_preserves_exact_scope_and_emits_original_commands(self):
        staged, _, cfg = self.staged()
        fields = self.base / 'FIELDS.json'
        a.write(fields, self.fields(staged))
        result = a.freeze(Path(cfg['output']) / 'SUPERVISOR_INPUTS.json', fields, a.sha(fields), self.base / 'freeze')
        spec = a.read(result['spec']['path'])
        self.assertEqual('mx.remaining18.supervisor001', spec['schema'])
        self.assertFalse(spec['automatic_replay'])
        self.assertEqual(staged['training_finals'], spec['training_finals'])
        self.assertEqual('validate', result['validate_argv'][3])
        self.assertEqual('supervise', result['supervise_argv'][3])
        self.assertFalse(Path(spec['run_root']).exists())

    def test_freeze_refuses_old_case_unknown_replay_cost_reset_and_enlargement(self):
        staged, _, cfg = self.staged()
        for name in ('old_case', 'elapsed_reset', 'cap_enlarge', 'incompatible_wall'):
            fields = self.fields(staged)
            if name == 'old_case': fields['proposal']['units'][0] = staged['completed_units'][0]
            elif name == 'elapsed_reset': fields['proposal']['inherited_elapsed_upper_s'] = 0
            elif name == 'cap_enlarge': fields['proposal']['new_native_caps']['live_controls'] += 1
            else: fields['supervisor']['wall_seconds'] = 100
            source = self.base / (name + '.json')
            a.write(source, fields)
            with self.assertRaises(ValueError):
                a.freeze(Path(cfg['output']) / 'SUPERVISOR_INPUTS.json', source, a.sha(source), self.base / name)
            self.assertFalse((self.base / name).exists())


if __name__ == '__main__':
    unittest.main()
