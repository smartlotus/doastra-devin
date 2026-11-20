"""Small offline fixtures for the archive and paired outcome auditor."""
import gzip
import io
import json
import tarfile
import unittest
from pathlib import Path
import tempfile

import numpy as np

from analyze_formal import (archive_members, check_checkpoint, pair_rows, proof, trace_summary,
                            verify_notebook_binding, completed_seed_group, aggregate_results)


class FormalAuditTests(unittest.TestCase):
    def test_endpoint_notebooks_bind_completed_seed_for_every_shard(self):
        spec = dict(contract_id="new", partition_mode="endpoint", completed_seed_group=dict(compact=proof(b"prefix")),
                    expected_paired_roots={"root": "a"*64})
        compute = dict(source_sha256="provider-source")
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "drive_relay").mkdir()
            for shard in (1, 2, 3):
                runtime = dict(spec, active_shard=shard, prefix=spec["completed_seed_group"]["compact"])
                body = json.dumps(dict(cells=[dict(cell_type="code",source=[f"cloud_job({runtime!r})"])] )).encode()
                (folder / "notebook.ipynb").write_bytes(body)
                (folder / "SHARD_PREPARED.json").write_text(json.dumps(dict(notebook=proof(body))))
                (folder / "drive_relay/TRANSFER_ATTEMPT.json").write_text(json.dumps(dict(
                    notebook_sha256=proof(body)["sha256"],compute=compute)))
                verify_notebook_binding(folder, compute, spec, dict(id=shard), None)
            runtime["prefix"] = proof(b"wrong")
            body = json.dumps(dict(cells=[dict(cell_type="code",source=[f"cloud_job({runtime!r})"])] )).encode()
            (folder / "notebook.ipynb").write_bytes(body)
            (folder / "SHARD_PREPARED.json").write_text(json.dumps(dict(notebook=proof(body))))
            (folder / "drive_relay/TRANSFER_ATTEMPT.json").write_text(json.dumps(dict(
                notebook_sha256=proof(body)["sha256"],compute=compute)))
            with self.assertRaisesRegex(ValueError, "completed seed"):
                verify_notebook_binding(folder, compute, spec, dict(id=3), None)

    def test_completed_seed_proofs_and_aggregate_pairs_time(self):
        endpoints = [dict(id=f"{arm}-{seed}",arm=arm,seed=seed) for seed in (954111001,954111002)
                     for arm in ("FTE256","FTE384","FTE256-V")]
        roots = [dict(id=f"r{i}",reset_seed=i) for i in range(20)]
        physical = {r["id"]: f"{i:064x}" for i,r in enumerate(roots)}
        trained = [dict(e,training=dict(status="COMPLETE",step=1000,presentations=16000))
                   for e in endpoints if e["seed"] == 954111001]
        def evaluations(selected):
            return [dict(endpoint_id=e["id"],root_id=r["id"],status="SUCCESS" if e["arm"] == "FTE384" else "TIMEOUT",
                         physical_root_sha256=physical[r["id"]]) for e in selected for r in roots]
        counts = dict(optimizer_updates=3000,controls=60000)
        compact = dict(contract_id="old",shard=1,status="COMPLETE",counts=counts,evaluations_count=60,
                       elapsed_seconds=7846.037684579,physical_roots=physical,archive=dict(bytes=3,sha256="a"*64))
        old_row = dict(shard=1,status="COMPLETE",counts=counts,elapsed_seconds=compact["elapsed_seconds"],
                       physical_roots=physical,endpoints=trained,evaluations=evaluations(trained),archive=compact["archive"])
        audit = dict(contract_id="old",shards=[old_row])
        spec = dict(contract_id="new",endpoints=endpoints,evaluation_roots=roots,expected_paired_roots=physical,
                    prior_attempts=[dict(active_seconds_upper_bound=1100)],parent_stage_seconds_cap=28800,
                    stage_cost=dict(qualification_actual_seconds=203.44,prior_failed_lease_upper_seconds=1100))
        with tempfile.TemporaryDirectory() as tmp:
            project = Path(tmp)
            compact_body = json.dumps(compact).encode()
            acceptance = dict(contract_id="old",shard=1,status="B02A_SHARD_ARCHIVED",provider_readback="FULL_BYTE_SHA256_PASS",
                              compact_result=proof(compact_body),uploaded=dict(compact["archive"],provider_readback="FULL_BYTE_SHA256_PASS"))
            bodies = dict(compact=compact_body,acceptance=json.dumps(acceptance).encode(),audit=json.dumps(audit).encode())
            pin = dict(contract_id="old",elapsed_seconds=compact["elapsed_seconds"])
            for name,body in bodies.items():
                (project / f"{name}.json").write_bytes(body)
                pin[name+"_path"], pin[name] = f"{name}.json", proof(body)
            spec["completed_seed_group"] = pin
            predecessor = completed_seed_group(project,spec)
            self.assertEqual(predecessor["source_contract_id"],"old")
            remaining = [e for e in endpoints if e["seed"] == 954111002]
            shards = [dict(shard=i,status="COMPLETE",counts=dict(optimizer_updates=1000,controls=20000),
                           elapsed_seconds=1000.,physical_roots=physical,endpoints=[endpoint],
                           evaluations=evaluations([endpoint])) for i,endpoint in enumerate(remaining,1)]
            report = aggregate_results(spec,shards,predecessor,dict(elapsed_seconds=203.44),[])
            self.assertEqual(len(report["shards"]),3)
            self.assertEqual(len(report["matrix_shards"]),4)
            self.assertEqual(report["cumulative_attempts"]["optimizer_updates"],6000)
            self.assertEqual(report["timing"]["formal_observed_active_seconds"],10846.037684579)
            self.assertAlmostEqual(report["timing"]["observed_stage_conservative_upper_seconds"],12149.477684579)
            self.assertEqual(report["analysis"]["decision"],"CAPACITY_DEVELOPMENT_SIGNAL")
            self.assertTrue(all(row["known_pairs"] == 20 for row in report["analysis"]["contrasts"]["FTE384"]["per_seed"].values()))
            partial = aggregate_results(spec,[],predecessor,dict(elapsed_seconds=203.44),[1,2,3])
            self.assertEqual(partial["analysis"]["endpoint_status"][remaining[0]["id"]], {"NOT_RUN":20})
            (project / "audit.json").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError,"audit digest"):
                completed_seed_group(project,spec)

    def test_tar_full_stream_and_member_bytes(self):
        body = b'{"status":"fixture"}\n'
        buffer = io.BytesIO()
        with tarfile.open(fileobj=buffer, mode="w") as tar:
            member = tarfile.TarInfo("TERMINAL.json")
            member.size = len(body)
            tar.addfile(member, io.BytesIO(body))
        raw = buffer.getvalue()
        archive = dict(proof(raw), members=[dict(path="TERMINAL.json", **proof(body))])
        self.assertEqual(archive_members(io.BytesIO(raw), archive, 10240), {"TERMINAL.json": body})
        with self.assertRaisesRegex(ValueError, "full archive identity differs"):
            archive_members(io.BytesIO(raw[:-1]+b"x"), archive, 10240)

    def test_trace_pairing_queue_and_terminal(self):
        digest = "e"*64
        raw_actions = np.array([[.2,.01]]*6, dtype=np.float32)
        action = raw_actions[0].tolist()
        raw_digest = proof(raw_actions.tobytes())["sha256"]
        events = [dict(kind="reset", step=0, physical_root_sha256=digest, observation_sha256=digest,
                       integration_sha256=digest, initially_successful=False, dxy_m=.1, yaw_deg=10.),
                  dict(kind="query", step=0, seed=None, raw=raw_actions.tolist(), raw_sha256=raw_digest,
                       served_sha256=raw_digest, eligible_lanes=6, observation_sha256=digest),
                  dict(kind="control", step=1, action=action, success=True, truncated=False,
                       dxy_m=.01, yaw_deg=1., observation_sha256=digest, integration_sha256=digest),
                  dict(kind="terminal", status="SUCCESS")]
        encode = lambda rows: b"".join((json.dumps(r)+"\n").encode() for r in rows)
        expected = dict(status="SUCCESS", controls=1, queries=1, physical_root_sha256=digest)
        bounds = [[.075,-.17],[.39,.17]]
        self.assertEqual(trace_summary(gzip.decompress(gzip.compress(encode(events))), bounds, 1000, expected)["status"], "SUCCESS")
        self.assertEqual(trace_summary(encode(events[:2])+b"{", bounds, 1000)["status"], "TECHNICAL_UNKNOWN")
        events[2]["action"][0] = .22
        with self.assertRaisesRegex(ValueError, "lane differs"):
            trace_summary(encode(events), bounds, 1000, expected)

    def test_paired_missingness_uses_all_planned_roots(self):
        result = pair_rows(["SUCCESS", "NOT_RUN", "ACTION_OUT_OF_ENVELOPE", "TECHNICAL_UNKNOWN"],
                           ["TIMEOUT", "SUCCESS", "SUCCESS", "NOT_RUN"])
        self.assertEqual((result["known_pairs"], result["wins"], result["losses"]), (2, 1, 1))
        self.assertEqual(result["full_denominator_bounds"], [-.5,.25])

    def test_checkpoint_numpy_safe_load_and_sampler_stream(self):
        import torch
        torch.set_num_threads(1)
        train = np.arange(945, dtype=np.int64)
        seed, step = 7, 1000
        rng = np.random.default_rng(seed)
        epochs, cursor = divmod(step*16, len(train))
        for _ in range(epochs+1):
            permutation = rng.permutation(train)
        endpoint = dict(arm="FTE256", seed=seed)
        identity = dict(contract_id="fixture", input_sha256="input", **endpoint)
        head = torch.nn.Sequential(torch.nn.Linear(266,256), torch.nn.LayerNorm(256), torch.nn.GELU(),
                                   torch.nn.Linear(256,256), torch.nn.LayerNorm(256), torch.nn.GELU(),
                                   torch.nn.Linear(256,12))
        parameters = {"head."+k:v for k,v in head.state_dict().items()}
        states = {i:dict(step=torch.tensor(1000.), exp_avg=torch.zeros_like(v), exp_avg_sq=torch.zeros_like(v))
                  for i,v in enumerate(parameters.values())}
        payload = dict(schema="ab-b-bottleneck-training-v1", step=step, presentations=16000,
                       loss=.1, frozen_fingerprint="a"*64, sampler_cursor=cursor,
                       sampler_permutation=permutation, numpy_rng=rng.bit_generator.state,
                       torch_cpu_rng=torch.zeros(5056,dtype=torch.uint8),
                       torch_cuda_rng=[torch.zeros(16,dtype=torch.uint8), torch.ones(16,dtype=torch.uint8)],
                       trainable=parameters,
                       optimizer=dict(param_groups=[dict(params=list(states), lr=3e-4, weight_decay=0.)], state=states),
                       binding=dict(identity=identity, total_updates=1000, batch_size=16,
                                    indices_sha256=proof(train.tobytes())["sha256"], optimizer="AdamW", lr=3e-4,
                                    weight_decay=0., smooth_l1_beta=.02, grad_clip=10.))
        buffer = io.BytesIO()
        torch.save(payload, buffer)
        metadata = {}
        self.assertEqual(check_checkpoint(buffer.getvalue(), endpoint,
                         dict(contract_id="fixture",input_manifest_sha256="input"), train, step, .1, metadata), "a"*64)
        self.assertEqual(metadata["cuda_device_count"], 2)
        self.assertEqual(metadata["cpu"]["shape"], [5056])
        self.assertEqual([state["shape"] for state in metadata["cuda"]], [[16],[16]])
        self.assertNotEqual(metadata["cuda"][0]["sha256"], metadata["cuda"][1]["sha256"])
        for invalid in ([], [torch.zeros(16, dtype=torch.float32)]):
            payload["torch_cuda_rng"] = invalid
            buffer = io.BytesIO()
            torch.save(payload, buffer)
            with self.assertRaisesRegex(ValueError, "checkpoint.*RNG"):
                check_checkpoint(buffer.getvalue(), endpoint,
                                 dict(contract_id="fixture",input_manifest_sha256="input"), train, step, .1)


if __name__ == "__main__":
    unittest.main()
