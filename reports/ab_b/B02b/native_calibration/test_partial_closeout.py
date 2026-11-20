"""Genuinely shaped partial producer bytes, isolated CPU fixtures only."""
import copy
import gzip
from hashlib import sha256
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import partial_closeout as partial
import native_formal_entry as entry


def body(value):
    return (json.dumps(value,separators=(",",":"))+"\n").encode()


def pin(data):
    return dict(bytes=len(data),sha256=sha256(data).hexdigest())


def counts(**values):
    return {k:values.get(k,0) for k in partial.core.COUNT_KEYS}


class PartialFixtures(unittest.TestCase):
    def setUp(self):
        self.spec = json.loads((Path(__file__).parent/"FORMAL_FROZEN_001.json").read_bytes())
        self.manifest = json.loads((Path(__file__).parent/"FORMAL_MODEL_MANIFEST_001.json").read_bytes())
        self.spec["purpose"] = "CPU_FIXTURE_ONLY_NOT_SCIENTIFIC_EVIDENCE"
        self.spec.pop("contract_id")
        self.spec["contract_id"] = sha256(entry.canonical(self.spec)).hexdigest()
        self.stage = self.spec["shards"][0]
        self.eid = self.stage["endpoint_ids"][0]

    def trace(self,rid,physical,committed=True):
        action = np.asarray([[.23,0.]]*6,dtype=np.float32)
        digest = sha256(action.tobytes()).hexdigest()
        rows = [dict(kind="reset",step=0,physical_root_sha256=physical,observation_sha256="a"*64,
                     integration_sha256="c"*64,dxy_m=.03,yaw_deg=0.,initially_successful=False),
                dict(kind="query",step=0,seed=None,raw=action.tolist(),raw_sha256=digest,served_sha256=digest,
                     eligible_lanes=6,observation_sha256="a"*64),
                dict(kind="control",step=1,action=action[0].tolist(),success=True,truncated=False,dxy_m=.01,yaw_deg=0.,
                     observation_sha256="b"*64,integration_sha256="d"*64),dict(kind="terminal",status="SUCCESS")]
        raw = b"".join(body(r) for r in rows)
        compressed = gzip.compress(raw)
        name = self.eid+"__"+rid+"_fte6_TRACE.jsonl.gz"
        return name,compressed,dict(endpoint_id=self.eid,evaluation_root_id=rid,root_id=self.eid+"__"+rid,arm="fte6",status="SUCCESS",
            reset_seed=next(r["reset_seed"] for r in self.spec["evaluation_roots"] if r["id"] == rid),
            physical_root_sha256=physical,controls=1,queries=1,nfe=0,trace_file=name,compressed_trace=pin(compressed),
            trace_bytes=len(raw),trace_sha256=sha256(raw).hexdigest(),
            attempts=counts(controls=1,physics_steps=50,fte_queries=1,native_policy_queries=1,resets=1))

    def archived_partial(self):
        roots = self.spec["evaluation_roots"]
        r1,r2 = roots[0]["id"],roots[1]["id"]
        n1,b1,row = self.trace(r1,"1"*64)
        n2,b2,_ = self.trace(r2,"2"*64,False)
        mapping = dict(nq=1,nv=1,nbody=1,nsite=1,ngeom=0)
        observations = [dict(kind="reset" if i==0 else "control",step=i,time=.1*i,before_state_sha256=s,after_state_sha256=s,
            qpos=[float(i)],qvel=[0.],body_xpos=[[0.,0.,0.]],body_xquat=[[1.,0.,0.,0.]],site_xpos=[[0.,0.,0.]],contacts=[])
            for i,s in enumerate(("c"*64,"d"*64))]
        raw = b"".join(body(r) for r in observations)
        compressed = gzip.compress(raw)
        observer = self.eid+"__"+r1+"_PHYSICS.jsonl.gz"
        row["observer"] = dict(file=observer,compressed=pin(compressed),raw_bytes=len(raw),raw_sha256=sha256(raw).hexdigest())
        model = next(m for s in self.manifest["sources"] for m in s["models"] if m["id"] == self.eid)
        # No model is deserialized here. A literal fixture checkpoint tests the
        # parser's exact byte-pin path, not model-learning or real archive PASS.
        checkpoint = b"CPU_FIXTURE_ONLY_CHECKPOINT"
        model["checkpoint"] = pin(checkpoint)
        loaded = dict(endpoint_id=self.eid,binding=model["expected_binding"],checkpoint_schema=model["checkpoint_schema"],
            frozen_fingerprint=model["frozen_fingerprint"],optimizer_updates=0,checkpoint=dict(path="fixture.pt",**pin(checkpoint)))
        committed_counts = counts(controls=1,physics_steps=50,fte_queries=2,native_policy_queries=1,resets=1)
        latest_counts = counts(controls=2,physics_steps=100,fte_queries=3,native_policy_queries=2,resets=2)
        detail = dict(contract_id=self.spec["contract_id"],shard=1,mode="formal",status="INCOMPLETE",counts=committed_counts,
            pending=None,failure=None,models=[loaded],fits=[dict(endpoint_id=self.eid,fit=model["final_fit"])],
            parities=[dict(endpoint_id=self.eid,batch_size=1,source="historical_frames",cached_action_sha256="e"*64,
                           serving_action_sha256="e"*64,max_abs_action_difference_m=0.)],
            physical_roots={r1:"1"*64},sentinels=[],prefixes=[],evaluations=[row])
        detail_body = body(detail)
        compact = {k:v for k,v in detail.items() if k != "evaluations"}
        compact.update(status="NATIVE_CALIBRATION_INCOMPLETE",counts=latest_counts,elapsed_seconds=2405.,
            failure=dict(type="TimeoutExpired"),outer_failure=dict(type="TimeoutExpired"),evaluations_count=1,
            matrix_detail=dict(path="SHARD_RESULT.json",**pin(detail_body)))
        members = {"SHARD_RESULT.json":detail_body,"LEDGER.json":body(dict(contract_id=self.spec["contract_id"],counts=latest_counts,pending=None)),
            "PHYSICS_MODEL_MAP.json":body(mapping),"fixture.pt":checkpoint,n1:b1,n2:b2,observer:compressed}
        prefix = dict(expected_paired_roots={},prior_shards=[])
        return compact,members,prefix

    def states(self,data=None,submitted=True):
        return [dict(shard=i,save_or_intent=submitted if i==1 else False,data=data if i==1 else None,evidence_gap=None) for i in range(1,5)]

    def test_outer_timeout_keeps_newer_ledger_and_uncommitted_success_unknown(self):
        compact,members,prefix = self.archived_partial()
        data = partial.partial_data(self.spec,self.stage,compact,members,self.manifest,prefix)
        self.assertEqual(data["counts"]["controls"],2)
        self.assertTrue(data["active_cap_exceeded"])
        report = partial.reconcile(self.spec,self.manifest,self.states(data))
        self.assertEqual(len(report["rows"]),24)
        self.assertEqual(report["outcome_counts"],dict(SUCCESS=1,TECHNICAL_UNKNOWN=1,NOT_RUN=22))
        self.assertEqual(report["execution_status"],"GLOBAL_EXECUTION_INCOMPLETE")
        self.assertEqual(report["decision"],"INCOMPLETE_OR_INELIGIBLE")
        self.assertFalse(report["successor_admission"])
        self.assertEqual(report["budget"]["active_cap_exceeded_shards"],[1])
        self.assertEqual(report["budget"]["recorded_wrapper_elapsed_seconds"],2405.)

    def test_saved_without_archive_unknown_and_unsaved_successors_not_run(self):
        report = partial.reconcile(self.spec,self.manifest,self.states())
        self.assertEqual(report["outcome_counts"],dict(TECHNICAL_UNKNOWN=6,NOT_RUN=18))
        self.assertEqual(report["budget"]["raw_cost_upper"],self.stage["limits"])
        self.assertFalse(report["budget"]["counts_complete"])
        absent = partial.reconcile(self.spec,self.manifest,self.states(submitted=False))
        self.assertEqual(absent["outcome_counts"],dict(NOT_RUN=24))
        self.assertEqual(sum(absent["budget"]["raw_cost_upper"].values()),0)

    def test_missing_matrix_remains_unknown_even_when_no_trace_committed(self):
        compact = dict(contract_id=self.spec["contract_id"],shard=1,status="NATIVE_CALIBRATION_INCOMPLETE",elapsed_seconds=10.,counts={},pending="worker_not_started")
        data = partial.partial_data(self.spec,self.stage,compact,{},self.manifest,dict(expected_paired_roots={},prior_shards=[]))
        report = partial.reconcile(self.spec,self.manifest,self.states(data))
        self.assertEqual(report["outcome_counts"],dict(TECHNICAL_UNKNOWN=6,NOT_RUN=18))
        self.assertFalse(report["budget"]["counts_complete"])

    def test_missing_ledger_does_not_promote_a_matrix_success(self):
        compact,members,prefix = self.archived_partial()
        members.pop("LEDGER.json")
        data = partial.partial_data(self.spec,self.stage,compact,members,self.manifest,prefix)
        report = partial.reconcile(self.spec,self.manifest,self.states(data))
        self.assertEqual(report["outcome_counts"],dict(TECHNICAL_UNKNOWN=6,NOT_RUN=18))
        self.assertFalse(report["budget"]["counts_complete"])
        self.assertEqual(report["budget"]["raw_cost_upper"],self.stage["limits"])

    def test_initial_success_retained_and_physical_pair_substitution_refused(self):
        compact,members,prefix = self.archived_partial()
        data = partial.partial_data(self.spec,self.stage,compact,members,self.manifest,prefix)
        data["rows"][0]["status"] = "INELIGIBLE_INITIAL"
        report = partial.reconcile(self.spec,self.manifest,self.states(data))
        self.assertEqual(report["outcome_counts"]["INELIGIBLE_INITIAL"],1)
        self.assertEqual(report["planned_cells"],24)
        mismatched = dict(expected_paired_roots={r["id"]:"9"*64 for r in self.spec["evaluation_roots"]},prior_shards=[])
        with self.assertRaisesRegex(ValueError,"physical pairing"):
            partial.partial_data(self.spec,self.stage,compact,members,self.manifest,mismatched)


if __name__ == "__main__":
    unittest.main()
