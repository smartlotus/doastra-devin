"""Exercise the actual fallback archive code on interrupted CPU fixture files."""
import ast
import gzip
import json
from pathlib import Path
import tarfile
import tempfile
import time
import unittest

import native_formal_entry as entry


def fallback(wrapper,folder,partial_gzip=False):
    output,working = folder/"evidence",folder/"working"
    output.mkdir();working.mkdir()
    raw = b'{"kind":"reset","step":0}\n{"kind":"control","step":1}\n'
    (output/"endpoint__root_PHYSICS.jsonl").write_bytes(raw)
    (output/"endpoint__root_fte6_TRACE.jsonl").write_bytes(raw)
    if partial_gzip:
        (output/"endpoint__root_PHYSICS.jsonl.gz").write_bytes(gzip.compress(raw)[:12])
    entry.base.write(output/"LEDGER.json",dict(counts=dict(controls=1,physics_steps=50),pending="unknowncontrol"))
    node, = ast.parse(wrapper).body
    start = next(i for i,n in enumerate(node.body) if isinstance(n,ast.Expr) and isinstance(n.value,ast.Call)
                 and isinstance(n.value.func,ast.Attribute) and isinstance(n.value.func.value,ast.Name)
                 and n.value.func.value.id == "output" and n.value.func.attr == "mkdir")
    module = ast.fix_missing_locations(ast.Module(body=node.body[start:],type_ignores=[]))
    context = dict(Path=Path,time=time,tarfile=tarfile,read=entry.base.read,write=entry.base.write,proof=entry.base.proof,
        output=output,working=working,started=time.monotonic(),stage=dict(archive_cap_bytes=1024**2,limits=dict(controls=6000)),
        spec=dict(contract_id="CPU_FIXTURE_ONLY"),shard=1,formal_run=True,failure=dict(type="TimeoutExpired"))
    exec(compile(module,"actual-fallback-packaging-CPU-fixture","exec"),context)
    result = entry.base.read(working/"AB_B_B02A_RESULT.json")
    with tarfile.open(working/"AB_B_B02A_NATIVE.tar","r:") as archive:
        members = {m.name:archive.extractfile(m).read() for m in archive if m.isfile()}
    return result,members,raw


class PackagingFixtures(unittest.TestCase):
    def test_interrupted_gzip_is_preserved_and_raw_is_fully_recovered(self):
        parent = entry.ROOT/".runtime/ab_b_local_20261110"
        with tempfile.TemporaryDirectory(prefix="native-torn-gzip-CPU-FIXTURE-",dir=parent) as temporary:
            folder = Path(temporary)/"packaging"
            folder.mkdir()
            result,members,raw = fallback(entry.wrapper_source(),folder,partial_gzip=True)
            self.assertEqual(gzip.decompress(members["endpoint__root_PHYSICS.jsonl.gz"]),raw)
            self.assertEqual(len(members["endpoint__root_PHYSICS.jsonl.gz.PARTIAL"]),12)
            self.assertEqual(result["pending"],"unknowncontrol")

    def test_raw_physics_survives_the_actual_timeout_fallback(self):
        parent = entry.ROOT/".runtime/ab_b_local_20261110"
        with tempfile.TemporaryDirectory(prefix="native-packaging-CPU-FIXTURE-",dir=parent) as temporary:
            old,new = Path(temporary)/"old",Path(temporary)/"new"
            old.mkdir();new.mkdir()
            _,old_members,_ = fallback(entry.qualification.wrapper_source(),old)
            self.assertNotIn("endpoint__root_PHYSICS.jsonl.gz",old_members)
            result,members,raw = fallback(entry.wrapper_source(),new)
            self.assertEqual(gzip.decompress(members["endpoint__root_PHYSICS.jsonl.gz"]),raw)
            self.assertEqual(gzip.decompress(members["endpoint__root_fte6_TRACE.jsonl.gz"]),raw)
            self.assertNotIn("endpoint__root_PHYSICS.jsonl",members)
            self.assertEqual(result["pending"],"unknowncontrol")
            self.assertEqual(result["failure"],dict(type="TimeoutExpired"))
            self.assertNotEqual(result["status"],"COMPLETE")


if __name__ == "__main__":
    unittest.main()
