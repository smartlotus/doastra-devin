"""Small terminal evidence archive; checkpoints already have provider receipts.

Never recursively archive the case root: it also holds Base weights and private
access-only credentials. Only the explicit original-owner evidence set is used.
"""
import argparse
import json
from pathlib import Path
import tarfile
from .core import sha,write
from .acceptance import counts

ROOT_FILES=("CONTRACT.json","ASSET_REVISIONS.json","ENVIRONMENT_SOURCE_LOCK.json",
    "ENVIRONMENT_OVERLAY_R2.json","TOKENIZER_FILES.json","TOKENIZER_PROCESSOR_RESULT.json",
    "PUBLIC_STORAGE.json","LOADING_main.json","LOADING_replay.json","CENSUS_main.json","CENSUS_replay.json",
    "main_EXIT.json","replay_EXIT.json","RESULT_main.json","RESULT_replay.json","LOOP_RESULT.json",
    "main_CALLS.jsonl","replay_CALLS.jsonl","main.log","replay.log")


def export(root,output):
    root=Path(root).resolve();output=Path(output).resolve()
    output.parent.mkdir(parents=True,exist_ok=True)
    paths=[root/name for name in ROOT_FILES if (root/name).is_file()]
    paths.extend(root.glob("receipts/*.json"))
    paths.extend(root.glob("provider_receipts/*.json"))
    paths.extend([p for p in (root/"input/INPUT.json",) if p.is_file()])
    manifest=[]
    for p in sorted(set(paths)):
        p.resolve().relative_to(root)
        if p.is_symlink() or any(part.startswith(".") for part in p.relative_to(root).parts):
            raise ValueError("Evidence must not contain private paths or links")
        manifest.append(dict(path=p.relative_to(root).as_posix(),bytes=p.stat().st_size,sha256=sha(p)))
    with tarfile.open(output,"x") as tf:
        for item in manifest:tf.add(root/item["path"],arcname=item["path"],recursive=False)
    proof=dict(schema="pi0.small.terminal.evidence.v1",members=manifest,archive_sha256=sha(output),
        archive_bytes=output.stat().st_size,journal_observations=counts(root),
        missing_journals_do_not_prove_zero_execution=True,
        checkpoints="Referenced by per-generation provider receipts; never duplicated in this archive",
        excluded=[".private","base/model.safetensors","tokenizer","input/batch.npz","checkpoints/*.pt"])
    write(output.with_suffix(output.suffix+".json"),proof)
    return proof


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--root",required=True);p.add_argument("--output",required=True)
    a=p.parse_args();print(json.dumps(export(a.root,a.output)))
