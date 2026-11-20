"""Bind legitimately obtained exact assets and test the real native processor."""
import argparse
import hashlib
from pathlib import Path
import shutil
from .core import CAMERAS, TASK, Input, Processor, load_tokenizer, make_config, read, sha, write

ROOT = Path(__file__).resolve().parents[2]


def run(assets, output):
    import numpy as np
    import torch
    assets, output = Path(assets).resolve(), Path(output).resolve()
    output.relative_to(ROOT)
    output.mkdir(parents=True, exist_ok=False)
    revisions = read(ROOT / "plans/pi0_min_train_20261021/ASSET_REVISIONS.json")
    tokenizer_dir = output / "tokenizer"
    tokenizer_dir.mkdir()
    hashes = {}
    for row in revisions["tokenizer_files"]:
        source = assets / row["rfilename"]
        data = source.read_bytes()
        if len(data) != row["size"]: raise ValueError("Exact tokenizer file length differs: " + source.name)
        digest = hashlib.sha256(data).hexdigest()
        if "lfs" in row:
            if digest != row["lfs"]["sha256"]: raise ValueError("Published tokenizer LFS SHA differs")
        elif hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest() != row["blobId"]:
            raise ValueError("Published tokenizer git-blob identity differs: " + source.name)
        shutil.copyfile(source, tokenizer_dir/source.name)
        hashes[source.name] = digest
    lock = dict(repo=revisions["tokenizer_repo"], revision=revisions["tokenizer_revision"], files=hashes)
    write(output/"TOKENIZER_FILES.json",lock)
    tokenizer = load_tokenizer(tokenizer_dir,lock)
    cfg = make_config(ROOT/"plans/pi0_min_train_20261021/base/config.json")
    data = Input(ROOT/"reports/pi0_min_train_20261021/local_assets/input")
    stats = {"observation.state":data.manifest["stats"]["state"], "action":data.manifest["stats"]["action"]}
    from lerobot.policies.pi0.processor_pi0 import Pi0NewLineProcessor
    from lerobot.processor import (PolicyProcessorPipeline, RenameObservationsProcessorStep,
        AddBatchDimensionProcessorStep, TokenizerProcessorStep, DeviceProcessorStep, NormalizerProcessorStep)
    native = PolicyProcessorPipeline(steps=[RenameObservationsProcessorStep(rename_map={}),
        AddBatchDimensionProcessorStep(),Pi0NewLineProcessor(),
        TokenizerProcessorStep(tokenizer=tokenizer,max_length=48,padding_side="right",padding="max_length"),
        DeviceProcessorStep(device="cpu"),NormalizerProcessorStep(features={**cfg.input_features,**cfg.output_features},
            norm_map=cfg.normalization_mapping,stats=stats,eps=0.)],name="policy_preprocessor")
    saved = output/"native_processor"
    native.save_pretrained(saved)
    cold = output/"cold_native_processor"
    shutil.copytree(saved,cold)
    # Loading this serialized pipeline has no dependency on the first directory.
    saved.rename(output/"original_processor_inaccessible")
    reloaded = PolicyProcessorPipeline.from_pretrained(cold,config_filename="policy_preprocessor.json",
        local_files_only=True,overrides={"tokenizer_processor":{"tokenizer":load_tokenizer(tokenizer_dir,lock)},
                                        "device_processor":{"device":"cpu"}})
    actual = Processor(data.manifest["stats"],tokenizer)
    facts = []
    for cursor in range(3):
        raw = data.raw(cursor)
        custom = actual(raw)
        native_input = {"task":[TASK.rstrip("\n")], "observation.state":torch.from_numpy(raw["observation.state"].copy()).float(),
            "action":torch.from_numpy(raw["action"].copy()).float(),
            "action_is_pad":torch.from_numpy(raw["action_is_pad"].copy())}
        native_input.update({k:torch.from_numpy(raw[k].copy()).permute(0,3,1,2).float()/255 for k in CAMERAS})
        processed = reloaded(native_input)
        for key in (*CAMERAS,"observation.state","action","action_is_pad","observation.language.tokens","observation.language.attention_mask"):
            if not torch.equal(custom[key],processed[key]):
                raise ValueError("Native/custom real processor mismatch: " + key)
        facts.append(dict(anchor=data.manifest["anchors"][cursor], valid_count=int((~custom["action_is_pad"]).sum()),
            tokens=custom["observation.language.tokens"].tolist(),attention_mask=custom["observation.language.attention_mask"].tolist(),
            all_tensor_values_equal_native=True))
    result = dict(status="ACTUAL_PINNED_TOKENIZER_AND_NATIVE_PROCESSOR_COLD_RELOAD_PASS", fixed_repo=lock["repo"],
        fixed_revision=lock["revision"],files=hashes,normalization_eps=0.,
        note="Positive train-only std is pre-floored1e-6; eps0 matches explicit task normalization and inverse",
        rows=facts,model_constructions=0,actual_pi0_optimizer_updates=0,
        original_native_processor_directory_unavailable=True)
    write(output/"TOKENIZER_PROCESSOR_RESULT.json",result)
    return result


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--assets",required=True)
    p.add_argument("--output",required=True)
    args=p.parse_args()
    print(__import__("json").dumps(run(args.assets,args.output)))
