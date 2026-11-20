"""Exercise actual child exit/resume handling with a tiny non-scientific worker."""
import hashlib
import io
import json
from pathlib import Path
import sys
import tarfile
import tempfile
import time
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "research/ab_a"))
import a02_interface_cloud as cloud

CHILD = '''import hashlib,json,os,sys,time
from pathlib import Path
root=Path(sys.argv[2]);phase=sys.argv[3]
def put(name,value):
 target=root/name;temp=target.with_suffix('.part')
 temp.write_text(json.dumps(value));temp.replace(target)
if phase=='start':
 boundary=dict(run_id='fixture',case=0,copy=1,branch_control=13,worker_pid=os.getpid())
 put('PAUSE_READY.json',boundary)
 deadline=time.monotonic()+5
 while not (root/'STOP.json').exists():
  if time.monotonic()>deadline:raise RuntimeError('no STOP')
  time.sleep(.01)
 request=json.loads((root/'STOP.json').read_text())
 (root/'PAUSED_NATIVE.npz').write_bytes(b'fixture native checkpoint')
 (root/'PAUSED_CONTROLLER.json').write_text('{}')
 put('PAUSED.json',dict(request=request,worker_pid=os.getpid(),
  checkpoint_sha256=hashlib.sha256((root/'PAUSED_NATIVE.npz').read_bytes()).hexdigest(),
  controller_sha256=hashlib.sha256((root/'PAUSED_CONTROLLER.json').read_bytes()).hexdigest()))
 raise SystemExit(STOP_EXIT)
assert (root/'STOP_CONSUMED.json').is_file() and not (root/'STOP.json').exists()
put('CHILD_RESUMED.json',dict(pid=os.getpid()))
'''


class SupervisorTests(unittest.TestCase):
    def test_staging_selects_frozen_processors_from_extended_teacher_manifest(self):
        location = Path(__file__).resolve().parents[2] / ".runtime"
        location.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=location) as directory:
            root = Path(directory)
            teacher = root / "teacher"
            teacher.mkdir()
            processors = {f"processor_{i}.json": bytes([i]) for i in range(5)}
            def proof(body):
                return dict(bytes=len(body), sha256=hashlib.sha256(body).hexdigest())
            teacher_rows = []
            for name, body in (processors | {"model.safetensors": b"fixture", "info.json": b"{}",
                                               "README.md": b"attached notes"}).items():
                (teacher / name).write_bytes(body)
                teacher_rows.append(dict(path=name, **proof(body)))
            manifest = teacher / "AB_A_INPUT_MANIFEST.json"
            manifest.write_text(json.dumps(dict(files=teacher_rows)))
            archive = root / "fte.tar.gz"
            members = {"encoder.safetensors": b"fixture encoder", "ATTEMPT.json": b"{}",
                       "AB_A_FTE_PARITY.json": b"{}", "fte_parity_trace.npz": b"trace"}
            with tarfile.open(archive, "w:gz") as stream:
                for name, body in members.items():
                    member = tarfile.TarInfo(name)
                    member.size = len(body)
                    stream.addfile(member, io.BytesIO(body))
            heads = root / "heads"
            heads.mkdir()
            head_pins = {}
            for name in cloud.HEADS:
                body = name.encode()
                (heads / name).write_bytes(body)
                head_pins[name] = proof(body)
            head_manifest = heads / "AB_A_FTE_MANIFEST.json"
            head_manifest.write_text(json.dumps(dict(files=head_pins, teacher=dict(sha256="teacher"))))
            spec = dict(processor_pins={name: proof(body) for name, body in processors.items()} |
                        {"encoder.safetensors": proof(members["encoder.safetensors"])},
                        input_archive=dict(name=archive.name, **proof(archive.read_bytes()),
                                           files=[dict(name=name, **proof(body)) for name, body in members.items()]),
                        heads_manifest=proof(head_manifest.read_bytes()), head_pins=head_pins,
                        runtime=dict(teacher_sha256="teacher"))
            staged, staged_heads = cloud.stage_inputs(spec, root, root / "evidence", manifest)
            self.assertEqual({path.name for path in staged.iterdir()}, set(spec["processor_pins"]))
            self.assertEqual({path.name for path in staged_heads.iterdir()}, cloud.HEADS | {head_manifest.name})
            spec["processor_pins"]["processor_0.json"]["sha256"] = "0" * 64
            with self.assertRaisesRegex(ValueError, "manifest processor pin differs"):
                cloud.stage_inputs(spec, root, root / "corrupt", manifest)

    def exercise(self, stop_exit):
        location = Path(__file__).resolve().parents[2] / ".runtime"
        location.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=location) as directory:
            root = Path(directory)
            package = root / "ab_a"
            package.mkdir()
            (package / "__init__.py").write_text("")
            (package / "native_interface.py").write_text(CHILD.replace("STOP_EXIT", str(stop_exit)))
            evidence = root / "evidence"
            evidence.mkdir()
            spec = root / "spec.json"
            spec.write_text("{}")
            def guard(_, deadline):
                if time.monotonic() >= deadline:
                    raise TimeoutError("fixture timeout")
            with patch.object(cloud, "guard", side_effect=guard):
                if stop_exit != 75:
                    with self.assertRaisesRegex(RuntimeError, "committed pause"):
                        cloud.supervise(sys.executable, None, root, spec, evidence, "fixture", time.monotonic()+10)
                    self.assertFalse((evidence / "RESUME_PROCESS.json").exists())
                else:
                    cloud.supervise(sys.executable, None, root, spec, evidence, "fixture", time.monotonic()+10)
                    row = cloud.read(evidence / "RESUME_PROCESS.json")
                    self.assertNotEqual(row["previous_pid"], row["resumed_pid"])
                    self.assertEqual(cloud.read(evidence / "CHILD_RESUMED.json")["pid"], row["resumed_pid"])
                    self.assertEqual(cloud.read(evidence / "START_RETURN.json")["returncode"], 75)
                    self.assertEqual(cloud.read(evidence / "RESUME_RETURN.json")["returncode"], 0)

    def test_real_child_scoped_stop_and_fresh_process_resume(self):
        self.exercise(75)

    def test_phase_return_zero_cannot_masquerade_as_committed_pause(self):
        self.exercise(0)


if __name__ == "__main__":
    unittest.main()
