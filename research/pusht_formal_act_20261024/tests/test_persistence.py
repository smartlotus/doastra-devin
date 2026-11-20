"""Local fault fixtures only: no cloud, GPU, training, or actual provider claim."""
import copy
import hashlib
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import torch

from research.pusht_formal_act_20261024.portable_unit import state
from research.pusht_formal_act_20261024.portable_unit.manifest import atomic, read, sha, digest
from research.pusht_formal_act_20261024.portable_unit.checkpoint_store import commit, validate, receipt_metadata
from research.pusht_formal_act_20261024.portable_unit.provider_persistence import (
    Publisher, PersistenceUncertain, TIER, provider_receipt_path)
from research.pusht_formal_act_20261024.portable_unit.runtime_policy import provider_deadline_seconds
from research.pusht_formal_act_20261024.portable_unit.formal_identity import model_identity, contract
from research.pusht_formal_act_20261024.portable_unit.export_final import export_final
from research.pusht_formal_act_20261024.portable_unit.train_worker import load_capsule


class FixtureStore:
    """Protocol fixture, deliberately labelled unlike a real provider."""
    def __init__(self, private):
        self.private, self.api = private, self
        self.objects, self.calls = {}, []
        self.fail_after_upload = False
        self.corrupt_download = False

    def bind_namespace(self, manifest, line):
        self.calls.append("bind")

    def put(self, source, line, generation, checksum, size):
        self.calls.append("put")
        data = Path(source).read_bytes()
        assert len(data) == size and hashlib.sha256(data).hexdigest() == checksum
        file_id = "LOCAL_FIXTURE_" + generation
        result = dict(file_id=file_id, parent_id="LOCAL_FIXTURE_PARENT", line=line,
                      generation=generation, bytes=size, sha256=checksum, tier=TIER)
        self.objects[file_id] = (data, result)
        atomic(self.private / "uploads" / (line + "-" + generation + ".json"),
               dict(result, parent=result["parent_id"], status="CHUNK_IN_FLIGHT"))
        if self.fail_after_upload:
            raise OSError("fixture simulated response loss after remote completion")
        return result

    def metadata(self, file_id):
        self.calls.append("get_metadata")
        data, result = self.objects[file_id]
        return dict(size=len(data), parents=[result["parent_id"]],
                    appProperties=dict(sha256=result["sha256"]))

    def verify_bytes(self, file_id, checksum, size, output=None):
        self.calls.append("get_bytes")
        data, _ = self.objects[file_id]
        assert len(data) == size and hashlib.sha256(data).hexdigest() == checksum
        if output is not None:
            output.write(b"corrupted" if self.corrupt_download else data)
        return len(data)


class PersistenceTests(unittest.TestCase):
    def setUp(self):
        project = Path(__file__).resolve().parents[3]
        scratch = project / ".runtime/formal_act_20261024_tests"
        scratch.mkdir(parents=True, exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(dir=scratch)
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.run = self.root / "run"
        self.run.mkdir()
        self.store = FixtureStore(self.root / "private")
        self.publisher = Publisher(self.store, dict(parent_id="LOCAL_FIXTURE_PARENT"))

    def capsule(self, step=1, identity="fixture", platform=None):
        value = dict(step=step, model={"weight": torch.tensor([1., 2.])},
            optimizer={"state": {0: {"exp_avg": torch.tensor([.1, .2])}}},
            scheduler={"last_epoch": step}, sampler={"cursor": step}, rng=state.rng(),
            identity=identity, elapsed=1.0, platform=platform or {"fixture": True},
            sampled_windows=step*16, scaler=None, precision="fp32")
        source = self.root / ("step" + str(step) + ".pt")
        state.save(source, value)
        receipt = commit(source, self.run / "checkpoints", dict(step=step, identity=identity,
            platform=value["platform"], elapsed=1.0))
        return value, receipt

    def test_unknown_lease_is_not_a_fabricated_limit(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertIsNone(provider_deadline_seconds())
        for value in ("nan", "inf", "not-a-time", "0"):
            with patch.dict(os.environ, {"DOASTRA_PROVIDER_DEADLINE_EPOCH": value}):
                with self.assertRaises(RuntimeError):
                    provider_deadline_seconds()

    def test_atomic_json_and_capsule_never_overwrite(self):
        path = self.root / "immutable.json"
        atomic(path, {"first": True})
        with self.assertRaises(FileExistsError):
            atomic(path, {"second": True})
        self.assertEqual(read(path), {"first": True})
        value, receipt = self.capsule()
        original = sha(self.root / "step1.pt")
        with self.assertRaises(FileExistsError):
            state.save(self.root / "step1.pt", {"different": 1})
        self.assertEqual(sha(self.root / "step1.pt"), original)

    def test_restore_uses_provider_when_original_capsule_is_missing(self):
        value, receipt = self.capsule()
        atomic(self.run / "RUN.json", dict(identity="fixture"))
        self.publisher.checkpoint(receipt, self.run / "RUN.json")
        _, obj = validate(receipt)
        obj.unlink()  # Isolated failure fixture: simulate losing the old VM file.
        with self.assertRaises(ValueError):
            validate(receipt)
        restored = load_capsule(receipt, "fixture", value["platform"], self.publisher)
        self.assertEqual(state.fingerprint(value), state.fingerprint(restored))
        self.assertIn("get_bytes", self.store.calls)

    def test_corrupt_provider_download_cannot_restore(self):
        value, receipt = self.capsule()
        atomic(self.run / "RUN.json", dict(identity="fixture"))
        provider = self.publisher.checkpoint(receipt, self.run / "RUN.json")
        self.store.corrupt_download = True
        with self.assertRaisesRegex(ValueError, "Fresh provider archive differs"):
            self.publisher.restore_checkpoint(provider, receipt)

    def test_offload_preserves_original_provider_and_receipts(self):
        atomic(self.run / 'RUN.json', dict(identity='fixture'))
        receipts = []
        for step in range(4):
            value, receipt = self.capsule(step)
            self.publisher.checkpoint(receipt, self.run / 'RUN.json')
            receipts.append(receipt)
        calls = list(self.store.calls)
        self.assertEqual(self.publisher.offload_cache(self.run/'checkpoints'), 1)
        self.assertEqual(self.store.calls, calls)  # No provider deletion or replacement.
        self.assertTrue(all(path.exists() for path in receipts))
        with self.assertRaises(ValueError): validate(receipts[1])
        for index in (0, 2, 3): validate(receipts[index])
        restored = self.publisher.restore_checkpoint(provider_receipt_path(receipts[1]), receipts[1])
        self.assertEqual(sha(restored), receipt_metadata(receipts[1])['sha256'])

    def test_committed_provider_with_missing_local_receipt_is_reconciled(self):
        _, receipt = self.capsule()
        atomic(self.run/'RUN.json', dict(identity='fixture'))
        with patch('research.pusht_formal_act_20261024.portable_unit.provider_persistence.atomic', side_effect=OSError('fixture disk failure')):
            with self.assertRaises(PersistenceUncertain): self.publisher.checkpoint(receipt, self.run/'RUN.json')
        result = self.publisher.reconcile_checkpoint(receipt, self.run/'RUN.json')
        self.assertEqual(self.store.calls.count('put'), 1)
        self.assertEqual(read(result)['status'], 'PROVIDER_COMMITTED_READBACK_PASS')

    def test_uncertain_write_reconciles_original_id_without_another_put(self):
        _, receipt = self.capsule()
        atomic(self.run / "RUN.json", dict(identity="fixture"))
        self.store.fail_after_upload = True
        with self.assertRaises(PersistenceUncertain):
            self.publisher.checkpoint(receipt, self.run / "RUN.json")
        self.assertFalse(provider_receipt_path(receipt).exists())
        target = self.publisher.reconcile_checkpoint(receipt, self.run / "RUN.json")
        self.assertEqual(self.store.calls.count("put"), 1)
        self.assertEqual(read(target)["reconciliation"], "GET_ONLY_ORIGINAL_STABLE_ID")
        self.assertEqual(read(target)["file_id"], next(iter(self.store.objects)))

    def test_changed_receipt_cannot_reconcile(self):
        _, receipt = self.capsule()
        atomic(self.run / "RUN.json", dict(identity="fixture"))
        self.store.fail_after_upload = True
        with self.assertRaises(PersistenceUncertain):
            self.publisher.checkpoint(receipt, self.run / "RUN.json")
        changed = read(receipt); changed["elapsed"] = 200
        atomic(receipt, changed, replace=True)
        with self.assertRaisesRegex(ValueError, "archive content differs"):
            self.publisher.reconcile_checkpoint(receipt, self.run / "RUN.json")
        self.assertEqual(self.store.calls.count("put"), 1)

    def test_export_satisfies_actual_act_time_consumer(self):
        from research.act_time_20261021.formal_contract import validate_model_manifest
        item = dict(id="96_7101", dose=96, seed=7101)
        platform = {"fixture": True}
        out = "deliverables/pusht_formal_act_20261022/96_7101/"
        for name, data in (("data.json", {}), ("selection.json", {}),
                           ("config.json", {}), ("statistics.json", {"x": [1, 2]})):
            atomic(self.root / name, data)
        cfg = dict(contract_id="LOCAL_TEST_ONLY", experiment=dict(model_order=[item]),
            model_outputs={item["id"]: dict(manifest=out + "MODEL_MANIFEST.json")},
            data_manifest_sha256=sha(self.root / "data.json"),
            selection_sha256=sha(self.root / "selection.json"),
            config_sha256=sha(self.root / "config.json"),
            normalization_sha256=digest(read(self.root / "statistics.json")),
            source_sha256={}, native_environment_reference={"fixture": True})
        identity = model_identity(cfg, item, platform)
        value, receipt = self.capsule(5000, identity, platform)
        atomic(self.run / "RUN.json", dict(identity=identity, item=item, mode_family="formal",
                                            training_contract_id=cfg["contract_id"]))
        self.publisher.checkpoint(receipt, self.run / "RUN.json")
        atomic(self.run / "TERMINAL.json", dict(status="COMPLETE_FIXED_FINAL", step=5000,
            identity=identity, training_contract_id=cfg["contract_id"], checkpoint=str(receipt)))
        manifest_path = export_final(self.run, self.root, cfg, self.publisher)
        exported = read(manifest_path)
        files = dict(checkpoint=Path(receipt_metadata(receipt)["object"]),
                     config=Path("config.json"), data_manifest=Path("data.json"),
                     selection=Path("selection.json"), statistics=Path("statistics.json"),
                     training_run=Path(out)/"RUN.json", training_terminal=Path(out)/"TERMINAL.json",
                     final_receipt=Path(out)/"FINAL_COMMITTED.json",
                     model_provider_ref=Path(out)/"CHECKPOINT_PROVIDER_REF.json")
        files["checkpoint"] = Path(out) / files["checkpoint"]
        bindings = {k:dict(path=v.as_posix(), sha256=sha(self.root/v)) for k,v in files.items()}
        validate_model_manifest(exported, dict(final_step=5000, bindings=bindings), self.root)
        self.assertEqual(exported["tensor_fingerprint"], state.fingerprint(value["model"]))
        self.assertEqual(sha(self.root/out/"FINAL_COMMITTED.json"), sha(receipt))
        self.assertNotEqual(read(self.root/out/"CHECKPOINT_PROVIDER_REF.json")["sha256"],
                            exported["checkpoint_sha256"])
        with self.assertRaises(FileExistsError):
            export_final(self.run, self.root, cfg, self.publisher)


if __name__ == "__main__":
    unittest.main()
