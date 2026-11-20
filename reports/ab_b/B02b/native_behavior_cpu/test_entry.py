"""CPU input bindings stay downstream of all four genuine native audits."""
import copy
import importlib.util
import json
from pathlib import Path
import tempfile
import sys
import unittest
from unittest.mock import patch

path=Path(__file__).with_name("entry.py")
loader=importlib.util.spec_from_file_location("native_behavior_entry",path)
entry=importlib.util.module_from_spec(loader)
_prior_path=list(sys.path)
try:
    loader.loader.exec_module(entry)
finally:
    sys.path[:]=_prior_path


class EntryFixtures(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(prefix="behavior-binding-CPU-FIXTURE-",dir=entry.ROOT/".runtime/ab_b_local_20261110")
        self.addCleanup(self.temp.cleanup)
        self.runtime=Path(self.temp.name)
        self.physical={f"ncal-r{i:02d}":format(i,"064x") for i in range(1,7)}
        self.spec=dict(contract_id="CPU_FIXTURE_ONLY",shards=[dict(id=i,endpoint_ids=[f"fixture-e{i}"]) for i in range(1,5)])
        for i in range(1,5):
            folder=self.runtime/f"shard_{i:02d}";(folder/"drive_relay").mkdir(parents=True)
            compact=dict(contract_id=self.spec["contract_id"],shard=i,status="COMPLETE",pending=None,failure=None,
                physical_roots=self.physical,evaluations_count=6,archive=dict(name="fixture.tar",bytes=i,sha256=format(i,"064x"),members=[]))
            cp=folder/"drive_relay/AB_B_B02A_RESULT.json";self.put(cp,compact)
            accepted=dict(contract_id=self.spec["contract_id"],shard=i,provider_readback="FULL_BYTE_SHA256_PASS",
                compact_result=entry.base.proof(cp),uploaded={k:compact["archive"][k] for k in ("bytes","sha256")},
                compute=dict(ref=f"fixture/never-saved-{i}"))
            ap=folder/"ARCHIVE_ACCEPTANCE.json";self.put(ap,accepted)
            audit=dict(contract_id=self.spec["contract_id"],shard=i,status="NATIVE_FORMAL_SHARD_ARCHIVE_PASS",
                planned_cells=6,observed_cells=6,physical_roots=self.physical,compact_proof=entry.base.proof(cp),
                acceptance_proof=entry.base.proof(ap),archive=compact["archive"])
            self.put(folder/"NATIVE_AUDIT.json",audit)

    @staticmethod
    def put(path,value):path.write_text(json.dumps(value),encoding="utf8")

    def test_all_four_cellsources_and_actual_proofs_required(self):
        with patch.object(entry.formal,"load",return_value=(self.spec,{})),patch.object(entry.formal,"accepted_prefix",return_value=dict(expected_paired_roots=self.physical)) as prefix:
            _,_,sources=entry.source_bindings(self.runtime)
            prefix.assert_called_once_with(self.spec,5,self.runtime)
            self.assertEqual([s["shard"] for s in sources],[1,2,3,4])
            self.assertEqual([s["kernel_source"] for s in sources],[f"fixture/never-saved-{i}/1" for i in range(1,5)])
            p=self.runtime/"shard_03/drive_relay/AB_B_B02A_RESULT.json"
            changed=json.loads(p.read_bytes());changed["archive"]["sha256"]="f"*64;self.put(p,changed)
            with self.assertRaisesRegex(ValueError,"All four actual"):entry.source_bindings(self.runtime)

    def test_missing_genuine_prefix_cannot_create_cpu_runtime(self):
        target=self.runtime/"not-created"
        with patch.object(entry,"RUNTIME",target),patch.object(entry,"source_bindings",side_effect=FileNotFoundError("originalfourthauditmissing")):
            with self.assertRaises(FileNotFoundError):entry.freeze()
        self.assertFalse(target.exists())


if __name__=="__main__":unittest.main()
