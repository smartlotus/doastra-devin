import copy
import hashlib
import io
import json
from pathlib import Path
import sys
import subprocess
import tarfile
import tempfile
import time
import unittest
from urllib.error import URLError
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "research/ab_a"))
import a02_ci_transfer as transfer
TEMP_ROOT = Path(__file__).resolve().parents[2] / ".runtime"
TEMP_ROOT.mkdir(exist_ok=True)


class Response(io.BytesIO):
    def __init__(self, body=b"", status=200, headers=None):
        super().__init__(body)
        self.status, self.headers = status, headers or {}


def fixture(fte=False, rng=False):
    run_id = ("ab_a_a02_rng_shadow_20261110_001" if rng else
              "ab_a_a02_fte_parity_20261110_001" if fte else "ab_a_a02_native_20261110_003")
    result_name = "AB_A_RNG_SHADOW.json" if rng else "AB_A_FTE_PARITY.json" if fte else "AB_A_NATIVE_RESULT.json"
    result = json.dumps({"run_id": run_id}).encode()
    members = ({result_name: result, "ATTEMPT.json": result, "encoder.safetensors": b"fixture weights",
                "fte_parity_trace.npz": b"synthetic trace bytes"} if fte else
               {result_name: result, "native_trace.npz": b"synthetic trace bytes"})
    if rng:
        members = {result_name: result, "ATTEMPT.json": result, "RNG_PROGRESS.json": result,
                   "rng_shadow_trace.npz": b"synthetic RNG trace"}
    output = io.BytesIO()
    with tarfile.open(fileobj=output, mode="w:gz") as archive:
        for name, body in members.items():
            info = tarfile.TarInfo(name)
            info.size = len(body)
            archive.addfile(info, io.BytesIO(body))
    body = output.getvalue()
    digest = hashlib.sha256(body).hexdigest()
    manifest = [{"name": name, "bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}
                for name, raw in members.items()]
    archive = dict(name=f"doastra_{run_id}_{digest[:16]}.tar.gz", bytes=len(body), sha256=digest, files=manifest)
    prep = dict(ref="lotus30/doastra-ab-a-a02-native-compute-20261110-003", kernel_id=144192030,
                version=1, provider_status="COMPLETE", source_sha256="a" * 64, run_id=run_id,
                automatic_replay=False, compact_names=["AB_A_NATIVE_RESULT.json"],
                archive={key: archive[key] for key in ("name", "bytes", "sha256")})
    spec = dict(run_id=run_id, archive=archive, prep=prep, folder_id="folder_1234567890",
                drive_file_id="file_1234567890", source_url="https://www.kaggleusercontent.com/archive",
                upload_url="https://www.googleapis.com/upload/drive/v3/files?upload_id=unique",
                drive_access_token="synthetic_credential_for_test_only", drive_expiry_epoch=time.time() + 3600,
                compact_results=[manifest[0]])
    return body, spec


class CloudTransferTests(unittest.TestCase):
    def test_invalid_archive_profile_has_no_drive_requests_or_transfer_intent(self):
        import operate_a02_ci_publish as publisher
        from unittest.mock import Mock

        _, spec = fixture()
        spec['run_id'] = spec['prep']['run_id'] = 'unregistered_profile'
        bound = dict(spec={'run_id': spec['run_id'], 'folder_id': spec['folder_id']},
            archive=spec['archive'], compute=spec['prep'], compact_result=spec['compact_results'][0])
        drive = Mock(access_token=spec['drive_access_token'], expiry=spec['drive_expiry_epoch'])
        def command(*args, **kwargs):
            return 'true' if args[:3] == ('gh', 'repo', 'view') else 'd'*40
        with tempfile.TemporaryDirectory(dir=TEMP_ROOT) as temporary:
            root = Path(temporary)
            folder = root/'ci_publisher'
            folder.mkdir()
            identity = {key: value for key, value in spec['prep'].items() if key != 'archive'}
            (root/'ARCHIVE_LOCATION.private.json').write_text(json.dumps(dict(
                identity=identity, archive=spec['archive'], url=spec['source_url'])))
            with patch.object(publisher, 'drive_session', return_value=drive), \
                    patch.object(publisher, 'command', side_effect=command), patch.object(publisher, 'allowed'):
                with self.assertRaisesRegex(transfer.TransferError, 'invalid_run_id'):
                    publisher.dispatch('a'*40, folder=folder, bound=bound)
            drive.request.assert_not_called()
            self.assertFalse((folder/'TRANSFER_ATTEMPT.json').exists())

    def test_distinct_publication_keeps_path_after_drive_folder_admission(self):
        import operate_a02_ci_publish as publisher

        _, spec = fixture(fte=True)
        bound = dict(spec={"run_id": spec["run_id"], "folder_id": spec["folder_id"]},
                     archive=spec["archive"], compute=spec["prep"], compact_result=spec["compact_results"][0])

        class Drive:
            # Match a freshly constructed real session whose persisted token
            # is stale: the first provider read refreshes it automatically.
            access_token, expiry = "", 0

            def request(self, method, url, **kwargs):
                self.access_token, self.expiry = spec["drive_access_token"], spec["drive_expiry_epoch"]
                if method == "POST":
                    return Response(headers={"Location": spec["upload_url"]})
                if url.endswith("/generateIds"):
                    value = {"ids": [spec["drive_file_id"]]}
                elif url.endswith(spec["folder_id"]):
                    value = {"id": spec["folder_id"], "trashed": False, "capabilities": {"canAddChildren": True}}
                else:
                    value = {"files": []}
                response = Response(json.dumps(value).encode())
                response.json = lambda: value
                return response

        def command(*args, **kwargs):
            if args[:3] == ("gh", "secret", "set"):
                self.assertEqual(json.loads(kwargs['data'])['drive_access_token'], spec['drive_access_token'])
            if args[:3] == ("gh", "repo", "view"):
                return "true"
            if args[:2] == ("git", "commit-tree"):
                return "c" * 40
            if args[:2] == ("git", "ls-remote"):
                return "c" * 40 + "\trefs/heads/test"
            return "d" * 40

        with tempfile.TemporaryDirectory(dir=TEMP_ROOT) as temporary:
            root = Path(temporary)
            folder = root / "ci_publisher"
            folder.mkdir()
            identity = {key: value for key, value in spec["prep"].items() if key != "archive"}
            (root / "ARCHIVE_LOCATION.private.json").write_text(json.dumps({
                "identity": identity, "archive": spec["archive"], "url": spec["source_url"]}))
            with patch.object(publisher, "drive_session", return_value=Drive()), \
                    patch.object(publisher, "command", side_effect=command), \
                    patch.object(publisher, "protect", return_value=b"fixture-only"), \
                    patch.object(publisher, "allowed"):
                attempt = publisher.dispatch("a" * 40, folder=folder, bound=bound)
            self.assertEqual(attempt["drive_file_id"], spec["drive_file_id"])
            self.assertTrue((folder / "TRANSFER_ATTEMPT.json").is_file())
            self.assertTrue((folder / "TRANSFER_PUSHED.json").is_file())

    def test_fte_archive_accepts_only_its_complete_distinct_inventory(self):
        body, spec = fixture(fte=True)
        transfer.parse_spec(json.dumps(spec))
        with tempfile.TemporaryDirectory(dir=TEMP_ROOT) as folder:
            path = Path(folder) / "fte.tar.gz"
            path.write_bytes(body)
            transfer.verify_members(path, spec["archive"])
            corrupt = copy.deepcopy(spec["archive"])
            corrupt["files"][2]["sha256"] = "f" * 64
            with self.assertRaisesRegex(transfer.TransferError, "member_sha256"):
                transfer.verify_members(path, corrupt)
        for mutate in (lambda value: value["archive"]["files"].pop(),
                       lambda value: value["archive"]["files"][2].update(name="native_trace.npz"),
                       lambda value: value["prep"].update(run_id="ab_a_a02_native_20261110_006"),
                       lambda value: value.update(compact_results=[value["archive"]["files"][2]])):
            bad = copy.deepcopy(spec)
            mutate(bad)
            with self.assertRaises(transfer.TransferError):
                transfer.parse_spec(json.dumps(bad))

    def test_editor_fallback_rejects_pending_ci_upload_before_provider_access(self):
        import operate_a02_publisher as publisher

        with tempfile.TemporaryDirectory(dir=TEMP_ROOT) as folder:
            root = Path(folder)
            (root / "ci_publisher").mkdir()
            (root / "ci_publisher/TRANSFER_ATTEMPT.json").write_text("{}")
            with patch.object(publisher, "PUBLISH", root / "publisher"):
                with self.assertRaisesRegex(FileExistsError, "existing A02 archive publisher"):
                    publisher.stage(None)

    def test_cloud_transfer_requires_full_drive_bytes(self):
        self.check_full_readback(fte=False)

    def test_fte_cloud_transfer_requires_full_drive_bytes(self):
        self.check_full_readback(fte=True)

    def test_rng_cloud_transfer_requires_full_drive_bytes(self):
        self.check_full_readback(fte=False, rng=True)

    def check_full_readback(self, fte, rng=False):
        body, spec = fixture(fte=fte, rng=rng)
        meta = dict(id=spec["drive_file_id"], parents=[spec["folder_id"]], trashed=False,
                    name=spec["archive"]["name"], size=str(len(body)), sha256Checksum=spec["archive"]["sha256"])

        class Opener:
            def __init__(self, readback):
                self.readback = readback
                self.uploads = 0

            def open(self, request, timeout):
                if request.full_url == spec["source_url"]:
                    self_outer.assertNotIn("Authorization", request.headers)
                    return Response(body)
                if request.full_url == spec["upload_url"]:
                    self_outer.assertEqual(request.data, body)
                    self_outer.assertNotIn("Authorization", request.headers)
                    self.uploads += 1
                    return Response(json.dumps({"id": spec["drive_file_id"]}).encode())
                self_outer.assertEqual(request.headers["Authorization"], "Bearer " + spec["drive_access_token"])
                return Response(self.readback if request.full_url.endswith("alt=media") else json.dumps(meta).encode())

        self_outer = self
        good = Opener(body)
        receipt = transfer.transfer(transfer.parse_spec(json.dumps(spec)), good)
        self.assertEqual(good.uploads, 1)
        self.assertEqual(receipt["uploaded"]["provider_readback"], "FULL_BYTE_SHA256_PASS")
        self.assertEqual(receipt["compute"], spec["prep"])
        self.assertEqual(receipt["archive"]["files"], spec["archive"]["files"])
        self.assertEqual(receipt["scientific_calls"], 0)
        with self.assertRaisesRegex(transfer.TransferError, "byte_proof"):
            transfer.transfer(spec, Opener(body[:-1] + bytes([body[-1] ^ 1])))
        meta["parents"] = ["a_different_destination"]
        with self.assertRaisesRegex(transfer.TransferError, "metadata_mismatch"):
            transfer.transfer(spec, Opener(body))

    def test_corrupted_member_rejected_before_upload(self):
        body, spec = fixture()
        spec["archive"]["files"][1]["sha256"] = "f" * 64
        with tempfile.TemporaryDirectory(dir=TEMP_ROOT) as folder:
            path = Path(folder) / "archive.tar.gz"
            path.write_bytes(body)
            with self.assertRaisesRegex(transfer.TransferError, "member_sha256"):
                transfer.verify_members(path, spec["archive"])

    def test_binding_rejects_cross_run_and_untrusted_endpoints(self):
        _, spec = fixture()
        for key, value in (("run_id", "ab_a_a02_native_20261110_004"),
                           ("source_url", "https://untrusted.example/archive"),
                           ("upload_url", "https://www.googleapis.com/redirect?upload_id=unique")):
            bad = copy.deepcopy(spec)
            bad[key] = value
            with self.subTest(key=key), self.assertRaises(transfer.TransferError):
                transfer.parse_spec(json.dumps(bad))
        bad = copy.deepcopy(spec)
        bad["prep"]["provider_status"] = "RUNNING"
        with self.assertRaises(transfer.TransferError):
            transfer.parse_spec(json.dumps(bad))

    def test_uncertain_upload_queries_same_session_before_continuing(self):
        body, spec = fixture()
        calls = []

        class Opener:
            def open(self, request, timeout):
                calls.append((request.full_url, request.headers["Content-range"]))
                if len(calls) == 1:
                    raise URLError("synthetic connection loss")
                if len(calls) == 2:
                    return Response(status=308, headers={"Range": "bytes=0-15"})
                if request.headers["Content-range"].endswith(f"-{len(body) - 1}/{len(body)}"):
                    return Response(json.dumps({"id": spec["drive_file_id"]}).encode())
                end = int(request.headers["Content-range"].split("-")[1].split("/")[0])
                return Response(status=308, headers={"Range": f"bytes=0-{end}"})

        with tempfile.TemporaryDirectory(dir=TEMP_ROOT) as folder, patch.object(transfer, "CHUNK_BYTES", 16), \
                patch.object(transfer.time, "sleep"):
            path = Path(folder) / "archive.tar.gz"
            path.write_bytes(body)
            transfer.upload_archive(Opener(), spec, path)
        self.assertEqual(calls[1][1], f"bytes */{len(body)}")
        self.assertTrue(calls[2][1].startswith("bytes 16-"))
        self.assertEqual({url for url, _ in calls}, {spec["upload_url"]})

    def test_real_child_bootstrap_imports_worker_from_explicit_directory(self):
        from a02_cloud_runtime import worker_args

        with tempfile.TemporaryDirectory(dir=TEMP_ROOT) as folder:
            result = subprocess.run(worker_args(sys.executable,
                "assert callable(run_probe);print('WORKER_IMPORTED_WITH_ZERO_CALLS')"),
                cwd=folder, capture_output=True, text=True, timeout=30, check=True)
        self.assertEqual(result.stdout.strip(), "WORKER_IMPORTED_WITH_ZERO_CALLS")


if __name__ == "__main__":
    unittest.main()
