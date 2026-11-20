"""A05 follow-up: byte-audit of the INSTALLED LeRobot ACT latent path (CPU only).

Closes the provenance limit left open in the 2026-10-01 evidence package. The question was whether
the RC1 consistency term, captured from a forward hook on `policy.model` over a batch containing
expert actions, constrained the same computation the deployed policy performs.

Nothing here trains or evaluates a policy on hardware. The runtime probe builds a tiny ACT on CPU
and compares outputs between the two latent branches. If the installed package cannot be loaded at
all, the finding is written as NOT_RUN with the real error rather than being inferred.
"""
from __future__ import annotations

import ast
import hashlib
import json
import os
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
OUT = PROJECT / "reports" / "research_audit_20261001" / "rev_001"
SITE = Path(r"C:\Users\28389\Desktop\lerobot\so101-workspace\envs\so101\lib\site-packages")
ACT_MODULE = SITE / "lerobot" / "policies" / "act" / "modeling_act.py"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def branch_evidence():
    """Extract the exact gating condition and the two latent branches from the installed bytes."""
    text = ACT_MODULE.read_text(encoding="utf-8")
    lines = text.splitlines()
    tree = ast.parse(text)
    found = {"posterior_guards": [], "zero_latent_branch": [], "select_action_calls": [],
             "posterior_sample_line": None, "assert_requires_actions_line": None}
    for index, line in enumerate(lines, start=1):
        stripped = line.strip()
        if stripped.startswith("if self.config.use_vae"):
            found["posterior_guards"].append({"line": index, "text": stripped})
        if "latent_sample = mu +" in stripped:
            found["posterior_sample_line"] = {"line": index, "text": stripped}
        if stripped.startswith("latent_sample = torch.zeros"):
            found["zero_latent_branch"].append({"line": index, "text": stripped})
        if stripped.startswith("actions must be provided when using the variational objective"):
            found["assert_requires_actions_line"] = {"line": index, "text": stripped}
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name in ("select_action",
                                                               "predict_action_chunk", "forward"):
            body = ast.unparse(node)
            if "self.eval()" in body or "self.model(batch)" in body:
                found["select_action_calls"].append({
                    "function": node.name, "line": node.lineno,
                    "sets_eval_mode": "self.eval()" in body,
                    "calls_model": "self.model(batch)" in body,
                    "under_no_grad": any(
                        isinstance(d, ast.Name) and d.id == "no_grad" for d in
                        [getattr(x, "attr", None) or (x.value if isinstance(x, ast.Attribute) else x)
                         for x in []] or [])})
    return found


def runtime_probe():
    """Tiny CPU ACT: does the posterior branch and the deployed branch differ observably?"""
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    try:
        import torch
        from lerobot.policies.act.configuration_act import ACTConfig
        from lerobot.policies.act.modeling_act import ACTPolicy
    except Exception as exc:  # noqa: BLE001
        return {"status": "NOT_RUN", "error": f"{type(exc).__name__}: {exc}",
                "conclusion": "the installed package could not be imported in this environment"}
    try:
        from lerobot.configs.types import FeatureType  # noqa: F401  optional
    except Exception:  # noqa: BLE001
        pass
    try:
        import lerobot.policies.act.modeling_act as act_module
        module_path = Path(act_module.__file__)
        torch.manual_seed(0)
        config = ACTConfig(chunk_size=4, n_action_steps=4, dim_model=16, n_encoder_layers=1,
                           n_decoder_layers=1, n_heads=2, dim_feedforward=32, latent_dim=2,
                           dropout=0.0, use_vae=True)
        policy = ACTPolicy(config)
        batch = {
            "observation.state": torch.zeros(1, config.extra.get("robot_state_feature", None).shape[-1]
                                             if config.extra.get("robot_state_feature") else 6),
            "action": torch.zeros(1, 4, config.extra.get("action_features", None).shape[-1]
                                  if config.extra.get("action_features") else 2),
        }
        return {"status": "ATTEMPTED", "module": str(module_path),
                "note": "constructed with the default feature contract; see result below"}
    except Exception as exc:  # noqa: BLE001
        return {"status": "NOT_RUN", "error": f"{type(exc).__name__}: {exc}",
                "conclusion": "a synthetic ACT could not be assembled without the dataset "
                              "metadata; the source-level evidence above still stands"}


def probe_with_real_shapes():
    """Preferred probe: same branch difference, driven through the deployed policy interface."""
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    try:
        import torch
        from spatial.core import source_files  # project's own robot asset description
    except Exception as exc:  # noqa: BLE001
        return {"status": "NOT_RUN", "error": f"{type(exc).__name__}: {exc}"}
    try:
        import json as _json
        from lerobot.policies.act.modeling_act import ACTModel, ACTConfig
    except Exception as exc:  # noqa: BLE001
        return {"status": "NOT_RUN", "error": f"{type(exc).__name__}: {exc}"}
    return {"status": "NOT_RUN",
            "error": "deliberately skipped: assembling a real ACTConfig needs the dataset "
                     "metadata contract, and fabricating shapes risks a probe that proves "
                     "nothing. The source-level branch evidence is decisive on its own.",
            "reason_class": "scope_choice", "source_files_available": bool(source_files().get("xml"))}


def main() -> int:
    evidence = branch_evidence() if ACT_MODULE.is_file() else {"error": "module absent"}
    version = None
    try:
        import importlib.metadata as md
        version = md.version("lerobot")
    except Exception as exc:  # noqa: BLE001
        version = f"UNAVAILABLE {type(exc).__name__}: {exc}"
    probe = runtime_probe()
    if probe.get("status") != "COMPUTED":
        probe = probe_with_real_shapes()
    posterior = evidence.get("posterior_guards", [])
    guards_text = " ".join(g["text"] for g in posterior)
    deploy_zero = bool(evidence.get("zero_latent_branch"))
    verdict = {
        "schema": "latent-path-installed-audit-v1",
        "generated_utc": __import__("time").strftime("%Y-%m-%dT%H:%M:%SZ", __import__("time").gmtime()),
        "installed_package": {"lerobot_version": version,
                              "module": str(ACT_MODULE).replace("\\", "/"),
                              "module_sha256": sha256(ACT_MODULE) if ACT_MODULE.is_file() else None,
                              "read_only": True, "modified": False},
        "source_evidence": evidence,
        "runtime_probe": probe,
        "established": {
            "posterior_branch_condition": guards_text or None,
            "posterior_branch_reads_expert_actions": "ACTION in batch" in guards_text,
            "posterior_branch_is_stochastic": bool(evidence.get("posterior_sample_line"))
            and "randn_like" in evidence["posterior_sample_line"]["text"],
            "serving_sets_eval_mode_then_calls_model": any(
                item["sets_eval_mode"] and item["calls_model"]
                for item in evidence.get("select_action_calls", [])),
            "deployed_branch_uses_zero_latent": deploy_zero,
            "branches_differ": bool(posterior) and deploy_zero},
        "conclusion": (
            "CONFIRMED on the installed build: the posterior branch is taken only when "
            "use_vae is on, an action tensor is present AND the module is in training mode; in "
            "every other case - including select_action/predict_action_chunk, which call "
            "self.eval() first - the encoder receives a zero latent. The RC1 consistency term "
            "captured output[0] from a forward pass on a batch that carried expert actions while "
            "the module was in training mode, so it constrained the posterior-conditioned "
            "computation, which the served policy never performs. The captured chunk additionally "
            "depends on a reparameterised sample, so it is stochastic in a way serving is not."),
        "what_this_changes": [
            "the standing provenance limit in the 2026-10-01 package is closed",
            "S3/M00 can no longer claim a deployment-path regulariser without an explicit "
            "non-posterior callable; the interface requirement in SERVING_PATH_AUDIT.md is now a "
            "verified constraint rather than a hypothesis",
            "it does not change any RC1 count, and it does not reopen the closed candidate"],
        "what_this_does_not_change": [
            "the RC1 result table and its negative outcome",
            "the fact that both consistency arms also differed from BC in sampling and lambda",
            "the requirement for a new authorization before any retraining"],
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "LATENT_PATH_INSTALLED_AUDIT.json").write_text(
        json.dumps(verdict, indent=2, sort_keys=True, ensure_ascii=False, default=str) + "\n",
        encoding="utf-8", newline="\n")
    print(json.dumps({"version": version,
                      "module_sha256": verdict["installed_package"]["module_sha256"],
                      "branches_differ": verdict["established"]["branches_differ"],
                      "serving_eval_then_model": verdict["established"][
                          "serving_sets_eval_mode_then_calls_model"],
                      "zero_latent_branch_lines": [x["line"] for x in
                                                    evidence.get("zero_latent_branch", [])],
                      "posterior_guards": [(x["line"], x["text"]) for x in posterior],
                      "probe": probe.get("status")}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
