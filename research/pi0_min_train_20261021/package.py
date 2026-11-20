"""Build and truly unpack the minimal task source and measured real input."""
from pathlib import Path
import argparse
import hashlib
import shutil
import tarfile
from .core import sha, write

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "reports/pi0_min_train_20261021/local_assets"


def main(tokenizer_case=None, storage_case=None):
    # Generic bootstrap/allocation now has dedicated E/L owners. Task-local
    # unexecuted adaptation drafts are not part of the scientific child capsule.
    source = sorted(p for p in (ROOT / "research/pi0_min_train_20261021").glob("*.py")
                    if p.name not in ("cloud.py", "sdk.py"))
    entries = {p.relative_to(ROOT).as_posix(): sha(p) for p in source}
    digest = hashlib.sha256("\n".join(f"{k} {v}" for k, v in entries.items()).encode()).hexdigest()
    bindings = dict(source_sha256=digest, input_sha256=sha(OUT/"input/INPUT.json"),
        environment_overlay_sha256=sha(ROOT/"plans/pi0_min_train_20261021/ENVIRONMENT_OVERLAY_R2.json"),
        tokenizer_sha256=sha(Path(tokenizer_case)/"TOKENIZER_FILES.json") if tokenizer_case else "NOT_BOUND",
        storage_sha256=sha(Path(storage_case)/"PUBLIC_STORAGE.json") if storage_case else "NOT_BOUND")
    import json
    package_id=hashlib.sha256(json.dumps(bindings,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    stage = OUT / ("package_" + package_id[:12])
    stage.mkdir(parents=True, exist_ok=False)
    for path in source:
        dest = stage / path.relative_to(ROOT)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, dest)
    for src, dst in ((ROOT / "plans/pi0_min_train_20261021/base/config.json", stage / "base/config.json"),
                     (ROOT / "plans/pi0_min_train_20261021/ENVIRONMENT_SOURCE_LOCK.json", stage / "ENVIRONMENT_SOURCE_LOCK.json"),
                     (ROOT / "plans/pi0_min_train_20261021/ENVIRONMENT_OVERLAY_R2.json", stage / "ENVIRONMENT_OVERLAY_R2.json"),
                     (ROOT / "plans/pi0_min_train_20261021/ASSET_REVISIONS.json", stage / "ASSET_REVISIONS.json")):
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)
    shutil.copytree(OUT / "input", stage / "input")
    if tokenizer_case:
        tokenizer_case=Path(tokenizer_case)
        shutil.copytree(tokenizer_case/"tokenizer",stage/"tokenizer")
        shutil.copytree(tokenizer_case/"cold_native_processor",stage/"native_processor")
        for name in ("TOKENIZER_FILES.json","TOKENIZER_PROCESSOR_RESULT.json"):
            shutil.copyfile(tokenizer_case/name,stage/name)
    if storage_case:
        for name in ("PUBLIC_STORAGE.json","NAMESPACE.json","drive_transport.py"):
            shutil.copyfile(Path(storage_case)/name,stage/name)
    task_id="PI0-MIN-TRAIN-20261022-R3" if tokenizer_case else ("PI0-MIN-TRAIN-20261021-R2" if storage_case else "PI0-MIN-TRAIN-20261021-R1")
    contract = dict(task_id=task_id, user_wall_cap="NO_USER_CAP", user_cu_cap="NO_USER_CAP",
        request_cutoff="NOT_APPLICABLE", daily_cutoff="NOT_APPLICABLE", provider_lease="NOT_EXPOSED_BY_INSTALLED_SDK",
        source_sha256=digest, source_files=entries, input_sha256=sha(stage / "input/INPUT.json"),
        package_id=package_id, asset_bindings=bindings,
        seed=721021, microbatch=1, accumulation=1, main_optimizer_updates=3, replay_optimizer_updates=1,
        main_training_forwards=3, replay_training_forwards=1, eval_episodes=0,
        pretrained_revision="6e245399ad403ccf02b8112b73cfdc2633068f38",
        transformers_commit="dcddb970176382c0fcf4521b0c0e6fc15894dfe0",
        replay_rtol=1e-5, replay_atol=1e-6, exact_input_counters_and_rng=True,
        authority="USER_STANDING_EXPERIMENT_AUTHORIZATION_20261016_AND_PARALLEL_MIN_20261021",
        purpose="REAL_INPUT_ENGINEERING_ONLY_NOT_FORMAL_TRAINING_OR_BEHAVIOR")
    write(stage / "CONTRACT.json", contract)
    write(ROOT / ("plans/pi0_min_train_20261021/CONTRACT_" + package_id[:12] + ".json"), contract)
    archive = OUT / (stage.name + ".tar")
    with tarfile.open(archive, "w") as tf:
        for path in sorted(stage.rglob("*")):
            if path.is_file(): tf.add(path, arcname=path.relative_to(stage).as_posix(), recursive=False)
    fresh = OUT / ("fresh_" + package_id[:12])
    fresh.mkdir()
    with tarfile.open(archive) as tf:
        for member in tf.getmembers():
            dest = (fresh / member.name).resolve()
            dest.relative_to(fresh.resolve())
            if not member.isfile(): raise ValueError("Only ordinary files in source package")
        tf.extractall(fresh)
    for path in stage.rglob("*"):
        if path.is_file() and sha(path) != sha(fresh / path.relative_to(stage)):
            raise ValueError("Cold extracted member SHA differs")
    receipt = dict(source_sha256=digest, package_id=package_id, asset_bindings=bindings,
        archive_sha256=sha(archive), archive_bytes=archive.stat().st_size,
        cold_root=str(fresh), member_sha256={p.relative_to(fresh).as_posix(): sha(p) for p in fresh.rglob("*") if p.is_file()},
        credentials_included=False, weights_included=False, input="real_3_anchor_50672B")
    write(ROOT / ("reports/pi0_min_train_20261021/PACKAGE_READBACK_" + package_id[:12] + ".json"), receipt)
    print(str(fresh))


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--tokenizer-case")
    p.add_argument("--storage-case")
    args=p.parse_args()
    main(args.tokenizer_case,args.storage_case)
