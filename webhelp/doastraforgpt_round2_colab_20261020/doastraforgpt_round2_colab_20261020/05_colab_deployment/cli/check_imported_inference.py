"""Actual ACT CPU load and compatibility inference; no physics/optimizer work."""
from pathlib import Path
from types import SimpleNamespace
import argparse
import importlib.util
import sys
import json
import time


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    args=p.parse_args();root=args.root.resolve()
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
    from portable_unit.manifest import verify,read,atomic
    from portable_unit.state import fingerprint
    m=verify(root)
    import torch,numpy as np
    from safetensors.torch import load_file
    torch.set_num_threads(2)
    spec=importlib.util.spec_from_file_location("frozen_colab_b1_inference",root/"frozen_model/__init__.py",submodule_search_locations=[str(root/"frozen_model")])
    package=importlib.util.module_from_spec(spec);sys.modules[spec.name]=package;spec.loader.exec_module(package)
    model=importlib.import_module("frozen_colab_b1_inference.vendor_model")
    recipe=read(root/"RECIPE.json")
    config=SimpleNamespace(**{k:recipe[k] for k in ("chunk_size","action_steps","dim_model","encoder_layers",
        "task_reference","control_memory","pretrained_backbone_weights")},device="cpu")
    policy=model.model(config,128).float()
    tensors=load_file(str(root/"model.safetensors"));policy.load_state_dict(tensors,strict=True)
    if fingerprint(policy.state_dict())!=m["model_fingerprint"]:raise ValueError("Actual loaded ACT tensors differ")
    policy.eval()
    with np.load(root/"PROBE_INPUT.npz",allow_pickle=False) as source:
        batch={k:torch.from_numpy(source[k]) for k in source.files}
    expected=np.load(root/"PROBE_EXPECTED.npy",allow_pickle=False)
    with torch.no_grad():actual=policy.predict_action_chunk(batch).cpu().numpy()
    probe=read(root/"INFERENCE_VERIFICATION.json")["target_platform_comparison"]
    error=float(np.max(np.abs(actual-expected)))
    result=dict(status="ACTUAL_LOCAL_CPU_ACT_IMPORT_AND_INFERENCE_COMPATIBILITY_PASS",step=10000,
        model_tensors_identical=True,max_absolute_prediction_error=error,
        rtol=probe["rtol"],atol=probe["atol"],shape=list(actual.shape),
        versions=dict(torch=torch.__version__,numpy=np.__version__),device="cpu",
        optimizer_updates=0,physics=0,renders=0,closed_loop_evaluation=False,student_learning="NOT_EVALUATED")
    if actual.shape!=expected.shape or not np.isfinite(actual).all() or not np.allclose(actual,expected,rtol=probe["rtol"],atol=probe["atol"]):
        result["status"]="INFERENCE_COMPATIBILITY_FAIL"
        atomic(root/"LOCAL_ACT_VERIFICATION.json",result)
        raise ValueError("Cross-platform inference exceeds frozen tolerance; preserve raw error and do not relax")
    atomic(root/"LOCAL_ACT_VERIFICATION.json",result)
    print(json.dumps(result,indent=2))


if __name__=="__main__":main()
