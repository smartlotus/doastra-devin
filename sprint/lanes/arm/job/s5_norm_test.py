"""S5 normalization-assertion test (required by BRIEF S5 / fixed training path).

Assert: the batch reaching policy.forward inside student_contract_v3.update()
is normalized — i.e. the pre-processor ran on it. Proof: raw action_xy[:,0]
always lies in [.075,.39] m (strictly positive); after z-score normalization
with bundle stats it takes negative values. Control: an identity pre-processor
yields all-positive actions — the test would therefore catch a skipped
pre-processor (the 2026-09-28 bug in spatial.student_train.update).

Runs on CPU with a stub policy and the REAL lerobot pre-processors built from
the registered ACT template config + the S4 bundle stats.

Args: PROJ_ROOT BUNDLE_JSON ACT_TEMPLATE_DIR
"""
import json, os, sys
from pathlib import Path

PROJ, BUNDLE, ACT_DIR = map(Path, sys.argv[1:4])
os.chdir(PROJ)
sys.path.insert(0, str(PROJ / "src"))
for p in ("/home/ubuntu/repos/doastra-devin/research/generalization",
          str(PROJ / "research" / "generalization")):
    if Path(p, "student_contract_v3.py").exists():
        sys.path.insert(0, p); break

import numpy as np
import torch

import spatial.core as core
core.SOURCE = PROJ.parent / "source"
from spatial.student_data import CachedDataset, SampleStream
from student_contract_v3 import update

REPO_ACT = Path("/home/ubuntu/repos/doastra-devin")
if ACT_DIR.exists():
    TEMPLATE = ACT_DIR


def recording_policy():
    class Stub(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.p = torch.nn.Parameter(torch.zeros(()))
            self.batches = []

        def forward(self, batch):
            self.batches.append({k: v.detach().cpu().clone()
                                 for k, v in batch.items() if torch.is_tensor(v)})
            return self.p + 1.0, {}

        def train(self, mode=True):
            return super().train(mode)
    return Stub()


def real_pre(bundle):
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.factory import make_pre_post_processors
    cfg = PreTrainedConfig.from_pretrained(str(TEMPLATE))
    cfg.device = "cpu"; cfg.pretrained_path = None
    tensors = {k: {s: torch.tensor(v, dtype=torch.float32) for s, v in vs.items()}
               for k, vs in bundle["stats"].items()}
    pre, _post = make_pre_post_processors(cfg, dataset_stats=tensors)
    return pre


def run_once(pre, dataset, stream, c):
    policy = recording_policy()
    opt = torch.optim.Adam(policy.parameters(), lr=1e-3)
    sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 1.0)
    row = update(policy, pre, opt, sch, dataset, stream, c, device="cpu")
    return row, policy


def main():
    bundle = json.loads(BUNDLE.read_text())
    ids = bundle["train_ids"][:8]
    dataset = CachedDataset(str(BUNDLE), ids)
    c = {"microbatch": 4, "accumulate": 1, "clip": 10.0}
    checks = []

    # raw sanity: action_x strictly positive in the raw domain
    raw = dataset.batch([(0, 0), (1, 0)], "cpu")
    assert float(raw["action"][..., 0].min()) > 0.0, "raw action_x expected positive"
    checks.append("raw action_x all positive (%.3f min)" % float(raw["action"][..., 0].min()))

    # control: identity pre -> forward sees unnormalized batch (bug detector)
    stream = SampleStream([r["frames"] for r in dataset.rows], 7)
    _, stub = run_once(lambda b: b, dataset, stream, c)
    assert float(stub.batches[0]["action"][..., 0].min()) > 0.0, \
        "control batch unexpectedly normalized"
    checks.append("identity-pre control: action_x stays positive")

    # real path: contract v3 update + real pre-processors -> normalized batch
    stream = SampleStream([r["frames"] for r in dataset.rows], 7)
    row, stub = run_once(real_pre(bundle), dataset, stream, c)
    a = stub.batches[0]["action"]
    s = stub.batches[0]["observation.state"]
    assert float(a.min()) < 0.0, "action not normalized: min=%.3f" % float(a.min())
    assert float(a.max()) < 20.0 and float(s.abs().max()) < 20.0, "scale looks unnormalized"
    assert row["preprocessor_applications"] == c["accumulate"]
    checks.append("contract-v3 update: normalized batch into forward "
                  "(action min %.2f, |state|max %.2f)" % (float(a.min()), float(s.abs().max())))

    print(json.dumps({"NORM_ASSERT_PASS": True, "checks": checks}, ensure_ascii=False))


main()
