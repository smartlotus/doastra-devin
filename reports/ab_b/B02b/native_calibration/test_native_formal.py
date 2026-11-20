"""CPU preparation fixtures, never real prefix receipts or provider requests."""
import ast
import copy
from datetime import datetime,timedelta,timezone
import json
from pathlib import Path
import tempfile
import unittest

import native_formal_entry as entry
import analyze_native_formal as analysis


def put(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,indent=2),encoding="utf8")


class FormalFixtures(unittest.TestCase):
    def setUp(self):
        entry.configure()
        self.temporary = tempfile.TemporaryDirectory(prefix="native-formal-CPU-FIXTURE-",dir=entry.ROOT/".runtime/ab_b_local_20261110")
        self.addCleanup(self.temporary.cleanup)
        self.runtime = Path(self.temporary.name)/"fixture_only"
        entry.freeze(self.runtime)
        self.spec,self.manifest = entry.load(self.runtime)

    def synthetic_prefix(self):
        """Invented test data stays inside the labelled temporary fixture."""
        target = self.runtime/"shard_01"
        target.mkdir()
        physical = {r["id"]:format(i+1,"064x") for i,r in enumerate(self.spec["evaluation_roots"])}
        counts = dict(controls=6000,physics_steps=300000,teacher_queries=0,teacher_nfe=0,
                      fte_queries=1003,native_policy_queries=1002,resets=6,optimizer_updates=0)
        source = dict(bytes=12345,sha256="f"*64)
        compact = dict(contract_id=self.spec["contract_id"],shard=1,status="COMPLETE",pending=None,failure=None,
                       physical_roots=physical,evaluations_count=6,counts=counts,archive=source)
        cp = target/"drive_relay/AB_B_B02A_RESULT.json"
        put(cp,compact)
        compute = dict(ref=self.spec["shards"][0]["cloud_ref"],kernel_id=999999999,version=1,provider_status="COMPLETE",
                       run_id=f"ab-b-b02a-{self.spec['contract_id'][:12]}-s01")
        accepted = dict(contract_id=self.spec["contract_id"],shard=1,provider_readback="FULL_BYTE_SHA256_PASS",
                        compact_result=entry.base.proof(cp),uploaded=source,compute=compute)
        ap = target/"ARCHIVE_ACCEPTANCE.json"
        put(ap,accepted)
        checked = dict(contract_id=self.spec["contract_id"],shard=1,status="NATIVE_FORMAL_SHARD_ARCHIVE_PASS",
                       compact_proof=entry.base.proof(cp),acceptance_proof=entry.base.proof(ap),counts=counts,
                       planned_cells=6,observed_cells=6,physical_roots=physical,archive=source,compute=compute,
                       contract_proof=entry.base.proof(self.runtime/"CONTRACT_FROZEN.json"),endpoint=self.spec["endpoints"][0])
        put(target/"NATIVE_AUDIT.json",checked)
        put(target/"SAVE_RESPONSE.json",dict(kernelId=compute["kernel_id"],versionNumber=1,ref="/code/"+compute["ref"]))
        return target,physical

    def test_freeze_keeps_all_models_proofs_and_known_opened_exclusions(self):
        self.assertLess(len(entry.canonical({k:v for k,v in self.spec.items() if k != "contract_id"})),48*1024)
        self.assertEqual(len(self.spec["forbidden_reset_sha256"]),321)
        self.assertEqual(len(self.spec["forbidden_reset_seeds"]),322)
        self.assertEqual(self.spec["evaluation"]["episodes"],24)
        self.assertEqual(self.spec["evaluation"]["independent_physical_units"],6)
        self.assertEqual([s["endpoint_ids"] for s in self.spec["shards"]],[[x] for x in entry.IDS])
        self.assertEqual(len([m for s in self.manifest["sources"] for m in s["models"]]),4)
        altered = copy.deepcopy(self.manifest)
        altered["sources"][-1]["models"][0]["expected_binding"]["lr"] = 3e-4
        (self.runtime/"MODEL_MANIFEST.json").write_bytes(entry.canonical(altered))
        with self.assertRaisesRegex(ValueError,"manifest bytes"):
            entry.load(self.runtime)

    def test_successor_refuses_before_a_genuine_prefix_exists(self):
        with self.assertRaises(FileNotFoundError):
            entry.prepare(self.spec,self.manifest,2,folder=self.runtime)
        self.assertFalse((self.runtime/"shard_02").exists())

    def test_synthetic_same_contract_prefix_and_actual_save_substitution(self):
        target,physical = self.synthetic_prefix()
        actual = entry.accepted_prefix(self.spec,2,self.runtime)
        self.assertEqual(actual["expected_paired_roots"],physical)
        self.assertEqual(actual,analysis.prefix_proofs(self.runtime,self.spec,2))
        saved = json.loads((target/"SAVE_RESPONSE.json").read_bytes())
        saved["kernelId"] += 1
        put(target/"SAVE_RESPONSE.json",saved)
        with self.assertRaisesRegex(ValueError,"actual prior Save"):
            entry.accepted_prefix(self.spec,2,self.runtime)
        with self.assertRaisesRegex(ValueError,"actual Save"):
            analysis.prefix_proofs(self.runtime,self.spec,2)

    def test_prepared_notebook_binds_manifest_and_rejects_a_relabelled_model(self):
        prepared = entry.prepare(self.spec,self.manifest,1,folder=self.runtime)
        target = self.runtime/"shard_01"
        # Only the parser/checker is exercised. This is not a real cloud receipt.
        compute = {"CPU_FIXTURE_ONLY":True}
        put(target/"drive_relay/TRANSFER_ATTEMPT.json",dict(notebook_sha256=prepared["notebook"]["sha256"],compute=compute))
        checker = analysis.notebook_checker(self.runtime,self.manifest)
        self.assertEqual(checker(target,compute,self.spec,self.spec["shards"][0]),self.spec["sources_sha256"])
        book = json.loads((target/"notebook.ipynb").read_bytes())
        code = "".join(book["cells"][0]["source"])
        tree = ast.parse(code)
        call = next(n for n in ast.walk(tree) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id == "cloud_job")
        runtime = ast.literal_eval(call.args[0])
        runtime["models_manifest"]["sources"][-1]["models"][0]["role"] = "parent"
        original = ast.get_source_segment(code,call.args[0])
        code = code.replace(original,repr(runtime))
        book["cells"][0]["source"] = code.splitlines(True)
        put(target/"notebook.ipynb",book)
        prepared["notebook"] = entry.base.proof(target/"notebook.ipynb")
        put(target/"SHARD_PREPARED.json",prepared)
        put(target/"drive_relay/TRANSFER_ATTEMPT.json",dict(notebook_sha256=prepared["notebook"]["sha256"],compute=compute))
        with self.assertRaisesRegex(ValueError,"model or same-contract prefix"):
            checker(target,compute,self.spec,self.spec["shards"][0])

    def test_quota_admits_whole_remaining_matrix_and_never_paid_capacity(self):
        low = dict(totalTimeAllowed="108000s",timeUsed="107790.271s",timeReserved="0s")
        with self.assertRaisesRegex(RuntimeError,"WAITING_FREE_GPU"):
            entry.quota_admission(self.spec,1,low)
        free = dict(low,timeUsed="0s")
        self.assertEqual(entry.quota_admission(self.spec,1,free)["remaining_lease_seconds"],9840)
        self.assertEqual(entry.quota_admission(self.spec,4,free)["remaining_lease_seconds"],2460)
        with self.assertRaisesRegex(RuntimeError,"WAITING_FREE_GPU"):
            entry.quota_admission(self.spec,1,dict(free,isPayToScaleEnabled=True))
        with self.assertRaisesRegex(RuntimeError,"WAITING_FREE_GPU"):
            entry.quota_admission(self.spec,1,dict(free,timeReserved="100000s"))


if __name__ == "__main__":
    unittest.main()
