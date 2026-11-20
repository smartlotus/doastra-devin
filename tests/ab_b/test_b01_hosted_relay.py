import io
import json
from pathlib import Path
import sys
import tarfile
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "research/ab_b"))
import drive_relay as relay
import drive_relay_worker as worker
import kaggle_drive_probe


FOLDER = "folder123456"
FILE = "result123456"
RUN = "ab-b-b01-fixture"
DIGEST = "a" * 64


def fixture():
    return {
        "source_url": "https://www.kaggleusercontent.com/evidence.tar",
        "drive_access_token": "fixturecredential" * 2,
        "drive_expiry_epoch": time.time() + 1600,
        "folder_id": FOLDER,
        "folder_name": "doastra-ab-b-fixture",
        "run_id": RUN,
        "archive": {"name": f"doastra_ab_b_{RUN}_{DIGEST[:16]}.tar", "bytes": 10240,
                    "sha256": DIGEST, "files": [{"name": "MATRIX.json", "bytes": 2, "sha256": DIGEST}]},
        "compute": {"ref": "lotus30/doastra-ab-b-fixture", "kernel_id": 123, "version": 1,
                    "provider_status": "COMPLETE", "source_sha256": DIGEST, "run_id": RUN,
                    "automatic_replay": False},
        "result": {"name": worker.RESULT_NAME, "bytes": 2, "sha256": DIGEST},
    }


def folder():
    return {"id": FOLDER, "name": "doastra-ab-b-fixture", "mimeType": "application/vnd.google-apps.folder",
            "trashed": False, "shared": False, "capabilities": {"canAddChildren": True}}


class Response(io.BytesIO):
    def __init__(self, status, headers=None):
        super().__init__(b"{}")
        self.status, self.headers = status, headers or {}


class HostedRelayTests(unittest.TestCase):
    def test_hosted_dispatch_refreshes_access_through_the_bound_private_folder(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            (root/"DRIVE_BINDING.json").write_text(json.dumps(dict(folder_id=FOLDER,name="doastra-ab-b-fixture")))
            args=SimpleNamespace(run_id=RUN,hosted_admission=True,folder_id=FOLDER,
                                 folder_name="doastra-ab-b-fixture")
            session=SimpleNamespace(session=MagicMock(),expiry=time.time()-60,access_token="expired-fixture")

            def refresh(drive,folder_id,folder_name):
                self.assertEqual((folder_id,folder_name),(FOLDER,"doastra-ab-b-fixture"))
                drive.expiry=time.time()+3500
                drive.access_token="fresh-fixture"

            body=json.dumps(dict(run_id=RUN,status="B01_EIGHT_CUT_NATIVE_PARITY_PASS",automatic_replay=False)).encode()
            with patch.object(relay,"bind_compute",return_value=({},fixture()["archive"],{},body,fixture()["source_url"])), \
                    patch.object(relay,"drive_session",return_value=session), \
                    patch.object(relay,"probe_folder",side_effect=refresh) as probe, \
                    patch.object(relay,"drive_credentials",side_effect=AssertionError("stale access read")), \
                    patch.object(relay,"prepare_transfer_ref",side_effect=RuntimeError("prepared")):
                with self.assertRaisesRegex(RuntimeError,"prepared"):
                    relay.dispatch(root,root,args)
            probe.assert_called_once()
            self.assertFalse((root/"drive_relay/TRANSFER_ATTEMPT.json").exists())

    def test_kaggle_probe_archive_is_a_fixed_synthetic_tar(self):
        body = kaggle_drive_probe.test_archive()
        self.assertEqual(relay.proof(body), {
            "bytes": 10240, "sha256": "4489c1d63b471d7f17cbb25a879ec520e1d95be19bab77a92988f93b7228ef04",
        })
        with tarfile.open(fileobj=io.BytesIO(body)) as source:
            self.assertEqual(source.getnames(), ["PROBE.txt"])
            self.assertEqual(source.extractfile("PROBE.txt").read(),
                             b"doastra AB-B B02a cloud Drive route probe 20261110-001\n")

    def test_hosted_admission_is_explicit_and_reserves_before_one_post(self):
        spec = fixture()
        raw = json.dumps(spec)
        self.assertEqual(worker.parse_spec(raw, hosted=True), spec)
        with self.assertRaises(worker.TransferError):
            worker.parse_spec(raw)
        location = "https://www.googleapis.com/upload/drive/v3/files?upload_id=fixture"
        with patch.object(worker, "drive_get", side_effect=[folder(), {"files": []}, {"ids": [FILE]}]), \
                patch.object(worker, "request", return_value=Response(200, {"Location": location})) as request, \
                patch("builtins.print") as emit:
            completed = worker.hosted_upload_session(None, spec)
        emit.assert_called_once_with(f"AB_B_DRIVE_RESERVED {FILE}", flush=True)
        request.assert_called_once()
        self.assertEqual(request.call_args.kwargs["method"], "POST")
        self.assertEqual(json.loads(request.call_args.kwargs["data"])["id"], FILE)
        self.assertEqual((completed["drive_file_id"], completed["upload_url"]), (FILE, location))

    def test_existing_object_or_shared_folder_prevents_creation(self):
        for responses in ([dict(folder(), shared=True)], [folder(), {"files": [{"id": FILE}]}]):
            with self.subTest(responses=responses), patch.object(worker, "drive_get", side_effect=responses), \
                    patch.object(worker, "request") as request:
                with self.assertRaises(worker.TransferError):
                    worker.hosted_upload_session(None, fixture())
                request.assert_not_called()

    def test_separate_metadata_read_matches_exact_id_folder_hash_and_properties(self):
        spec = fixture()
        meta = {"id": FILE, "name": spec["archive"]["name"], "parents": [FOLDER], "size": "10240",
                "sha256Checksum": DIGEST, "trashed": False, "shared": False,
                "appProperties": worker.archive_properties(spec)}
        with patch.object(worker, "drive_get", return_value=meta) as get:
            self.assertEqual(worker.hosted_metadata(None, spec, FILE), meta)
            get.assert_called_once()
        for changed in (dict(meta, parents=["anotherFolder"]), dict(meta, sha256Checksum="b" * 64)):
            with patch.object(worker, "drive_get", return_value=changed), self.assertRaises(worker.TransferError):
                worker.hosted_metadata(None, spec, FILE)

    def test_metadata_mode_with_missing_id_never_publishes(self):
        env = {"AB_B_TRANSFER_HOSTED": "1", "AB_B_TRANSFER_VERIFY": "1",
               "AB_B_TRANSFER_SPEC": json.dumps(fixture())}
        with patch.dict("os.environ", env, clear=True), patch.object(worker, "signal") as signals, \
                patch.object(worker, "hosted_upload_session") as publish, patch("builtins.print"):
            signals.SIGALRM = 14
            self.assertEqual(worker.main(), 1)
            publish.assert_not_called()
        self.assertIn("needs: transfer", relay.HOSTED_WORKFLOW)
        self.assertEqual(relay.logged_json('time TAG {"size":"10240"}\n', "TAG"), {"size": "10240"})

    def test_b02a_archive_requires_its_own_shard_and_size(self):
        run_id = f"ab-b-b02a-{DIGEST[:12]}-s01"
        _, result_name, source_name, cap = worker.output_profile(run_id)
        self.assertEqual(result_name, "AB_B_B02A_RESULT.json")
        value = dict(contract_id=DIGEST, shard=1, episodes=[], samples=[], counts={}, pending=None,
                     failure={"type": "fixture"}, automatic_replay=False)
        terminal = (json.dumps(value, indent=2) + "\n").encode()
        value["archive"] = dict(name=source_name, bytes=cap, sha256=DIGEST,
                                members=[dict(path="TERMINAL.json", **relay.proof(terminal))])
        archive = relay.result_archive(value, run_id, DIGEST, 1)
        self.assertEqual(archive["bytes"], 64 * 1024**2)
        with self.assertRaises(relay.RelayError):
            relay.result_archive(value, run_id, DIGEST, 2)
        value["pending"] = "tampered"
        with self.assertRaises(relay.RelayError):
            relay.result_archive(value, run_id, DIGEST, 1)
        value["pending"] = None
        value["archive"]["bytes"] += 1
        with self.assertRaises(worker.TransferError):
            relay.result_archive(value, run_id, DIGEST, 1)

    def test_student_state_archive_preserves_committed_and_interrupted_roots(self):
        run_id = f"ab-b-b02a-{DIGEST[:12]}-s01"
        planned = ["b02ag-r02", "b02ag-r19", "b02ag-r20", "b02ag-r21"]
        row = dict(root_id=planned[0], fte_replay_status="EXACT_ARCHIVED_REPLAY", teacher_status="SUCCESS",
                   trace_sha256=DIGEST, cut_sha256=DIGEST)
        result = dict(contract_id=DIGEST, shard=1, episodes=[row], samples=[], counts={}, pending="query",
                      failure={"type": "TimeoutError"}, automatic_replay=False,
                      diagnostic_type="student_state_correction", planned_root_ids=planned,
                      started_uncommitted_roots=planned[1:2], not_run_roots=planned[2:])
        terminal = (json.dumps(result, indent=2) + "\n").encode()
        row_bytes = (json.dumps(row) + "\n").encode()
        result["archive"] = dict(name="AB_B_B02A_NATIVE.tar", bytes=10240, sha256=DIGEST, members=[
            dict(path="TERMINAL.json", **relay.proof(terminal)),
            dict(path=planned[0] + "_DIAGNOSTIC.json", **relay.proof(row_bytes)),
            dict(path=planned[0] + "_DIAGNOSTIC_TRACE.jsonl", bytes=512, sha256=DIGEST),
            dict(path=planned[0] + "_CUT.npz", bytes=1024, sha256=DIGEST),
        ])
        self.assertEqual(relay.result_archive(result, run_id, DIGEST, 1)["bytes"], 10240)
        result["archive"]["members"][-1]["sha256"] = "b" * 64
        with self.assertRaisesRegex(relay.RelayError, "trace or cut"):
            relay.result_archive(result, run_id, DIGEST, 1)


if __name__ == "__main__":
    unittest.main()
