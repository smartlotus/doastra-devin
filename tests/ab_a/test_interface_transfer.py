"""Storage acceptance must preserve failed interface evidence without path escape."""
import copy
import hashlib
import io
import json
from pathlib import Path
import sys
import tarfile
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).parent))
from test_cloud_archive_transfer import fixture
import a02_ci_transfer as transfer


def interface_fixture():
    _, spec = fixture()
    run_id = "ab_a_a02_interface_20261111_001"
    bodies = {"AB_A_INTERFACE_RESULT.json": json.dumps({"run_id": run_id,
              "status": "CODE_NOT_QUALIFIED", "a03_open": False}).encode(),
              "START_STDOUT.txt": b"", "inputs/heads/head_6101.safetensors": b"fixture"}
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as archive:
        for name, body in bodies.items():
            member = tarfile.TarInfo(name)
            member.size = len(body)
            archive.addfile(member, io.BytesIO(body))
    body = buffer.getvalue()
    sha = hashlib.sha256(body).hexdigest()
    manifest = [dict(name=name, bytes=len(value), sha256=hashlib.sha256(value).hexdigest())
                for name, value in bodies.items()]
    archive = dict(name=f"doastra_{run_id}_{sha[:16]}.tar.gz", bytes=len(body), sha256=sha, files=manifest)
    spec.update(run_id=run_id, archive=archive, compact_results=[manifest[0]])
    spec["prep"].update(run_id=run_id, compact_names=["AB_A_INTERFACE_RESULT.json"],
                        archive={key: archive[key] for key in ("name", "bytes", "sha256")})
    return body, spec


class InterfaceTransferTests(unittest.TestCase):
    def test_failure_archive_and_empty_logs_are_stored_without_scientific_pass(self):
        body, spec = interface_fixture()
        self.assertEqual(transfer.parse_spec(json.dumps(spec))["run_id"], spec["run_id"])
        root = Path(__file__).resolve().parents[2] / ".runtime"
        root.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=root) as directory:
            path = Path(directory) / "fixture.tar.gz"
            path.write_bytes(body)
            transfer.verify_members(path, spec["archive"])
            corrupt = copy.deepcopy(spec["archive"])
            corrupt["files"][2]["sha256"] = "0" * 64
            with self.assertRaisesRegex(transfer.TransferError, "sha256"):
                transfer.verify_members(path, corrupt)

    def test_unsafe_cloud_member_paths_are_rejected_before_network(self):
        _, spec = interface_fixture()
        for name in ("../secret", "/absolute", "C:/absolute", "x\\y", "x//y", "x/./y", "x\ny"):
            with self.subTest(name=name):
                bad = copy.deepcopy(spec)
                bad["archive"]["files"][2]["name"] = name
                with self.assertRaises(transfer.TransferError):
                    transfer.parse_spec(json.dumps(bad))

    def test_manifest_must_include_unique_compact_result_and_stay_bounded(self):
        _, spec = interface_fixture()
        for mutate in (lambda value: value["archive"]["files"].append(value["archive"]["files"][1]),
                       lambda value: value["archive"]["files"].pop(0),
                       lambda value: value["archive"]["files"][2].update(bytes=128 * 1024**2),
                       lambda value: value.update(compact_results=[value["archive"]["files"][1]])):
            bad = copy.deepcopy(spec)
            mutate(bad)
            with self.assertRaises(transfer.TransferError):
                transfer.parse_spec(json.dumps(bad))

    def test_mechanism_archive_uses_its_own_512_mib_bound(self):
        _, spec = interface_fixture()
        run_id = 'ab_a_a03_mechanism_20261111_001'
        result_name = 'AB_A_MECHANISM_RESULT.json'
        spec['run_id'] = spec['prep']['run_id'] = run_id
        spec['archive']['name'] = f"doastra_{run_id}_{spec['archive']['sha256'][:16]}.tar.gz"
        spec['prep']['archive']['name'] = spec['archive']['name']
        spec['archive']['files'][0]['name'] = result_name
        spec['compact_results'] = [spec['archive']['files'][0]]
        spec['prep']['compact_names'] = [result_name]
        spec['archive']['files'][2]['bytes'] = 256*1024**2
        transfer.parse_spec(json.dumps(spec))
        spec['archive']['files'][2]['bytes'] = 512*1024**2
        with self.assertRaises(transfer.TransferError):
            transfer.parse_spec(json.dumps(spec))

    def test_paired_archive_accepts_192_members_and_512_mib_only_in_its_profile(self):
        _, spec = interface_fixture()
        run_id = 'ab_a_a04_pair_20261111_001'
        spec['run_id'] = spec['prep']['run_id'] = run_id
        spec['archive']['name'] = f"doastra_{run_id}_{spec['archive']['sha256'][:16]}.tar.gz"
        spec['prep']['archive']['name'] = spec['archive']['name']
        spec['archive']['files'][0]['name'] = 'AB_A_PAIR_RESULT.json'
        spec['prep']['compact_names'] = ['AB_A_PAIR_RESULT.json']
        spec['archive']['files'] += [dict(name=f'cut/{i:03}.npz', bytes=1, sha256='a'*64)
                                     for i in range(189)]
        spec['archive']['files'][2]['bytes'] = 256*1024**2
        transfer.parse_spec(json.dumps(spec))
        for mutate in (
                lambda value: value['archive']['files'].append(dict(name='extra', bytes=1, sha256='a'*64)),
                lambda value: value['archive']['files'][0].update(name='AB_A_MECHANISM_RESULT.json'),
                lambda value: value['archive']['files'][2].update(bytes=512*1024**2),
                lambda value: value['archive']['files'][0].update(bytes=256*1024+1)):
            bad = copy.deepcopy(spec)
            mutate(bad)
            with self.assertRaises(transfer.TransferError):
                transfer.parse_spec(json.dumps(bad))


if __name__ == "__main__":
    unittest.main()
