"""Back up only this CLI task, preserving the shared checkout and index."""
from pathlib import Path
import hashlib
import json
import os
import subprocess
import uuid

ROOT = Path(__file__).resolve().parents[2]
BRANCH = "codex/colab-cli-20261020"


def command(*args, data=None, env=None):
    return subprocess.run(args, cwd=ROOT, input=data, env=env, capture_output=True, check=True).stdout


def git(*args, **kwargs):
    return command("git", *args, **kwargs).decode().strip()


def sha(content):
    return hashlib.sha256(content).hexdigest()


def main():
    assert json.loads(command("gh", "repo", "view", "smartlotus/doastraforgpt", "--json", "isPrivate"))["isPrivate"]
    assert git("remote", "get-url", "origin") == "https://github.com/smartlotus/doastraforgpt.git"
    head = git("rev-parse", "HEAD")
    index = Path(git("rev-parse", "--git-path", "index"))
    if not index.is_absolute():
        index = ROOT / index
    index_sha = sha(index.read_bytes())
    remote = git("ls-remote", "origin", "refs/heads/" + BRANCH)
    parent = remote.split()[0] if remote else head
    paths = [p for p in (ROOT / "scripts/colab_cli_20261020").iterdir()
             if p.is_file() and p.suffix in {".py", ".ps1", ".bat", ".md", ".lock"}]
    report = ROOT / "reports/colab_cli_20261020"
    paths += [report / name for name in ("STATUS.json", "DEPLOYMENT_REPORT.md", "CLOUD_PREFLIGHT.json",
              "CLOUD_ENVIRONMENT_RESULT.json", "CLOUD_SETUP_EXIT.json", "FINAL_VERIFICATION.json", "MACHINE_IDENTITY.json")
              if (report / name).is_file()]
    for relative, extensions in (("research/pusht_round2_20261020_v1", {".py"}),
                                 ("plans/pusht_round2_20261020_v1", {".json", ".md"}),
                                 ("reports/pusht_round2_20261020_v1", {".json", ".md"}),
                                 ("research/pusht_pool_a160_20261021_v1", {".py"}),
                                 ("plans/pusht_pool_a160_20261021_v1", {".json", ".md"}),
                                 ("reports/pusht_pool_a160_20261021_v1", {".json", ".md", ".diff"}),
                                 ("deliverables/pusht_round2_20261020_v1", {".tar"})):
        paths += [p for p in (ROOT/relative).iterdir() if p.is_file() and p.suffix in extensions]
    paths += list((ROOT/"reports/pusht_round2_20261020_v1/handoff_history").glob("*.md"))
    training_source=ROOT/"deliverables/pusht_round2_20261020_v1/act_training_source"
    if training_source.exists():
        paths += [p for p in training_source.rglob('*') if p.is_file() and p.suffix in {'.py','.json'}]
    for review_id in ("s031_round2_linux_colab_review_20261020",
                      "s032_round2_vm_loss_closeout_20261021",
                      "s033_pool_a160_execution_review_20261021",
                      "s034_pool_a160_correction_gate_20261021",
                      "s035_pool_a160_compatibility_failure_20261021",
                      "s036_saved_timing_native_code_20261021",
                      "s037_saved_timing_lifecycle_20261021"):
        review=ROOT/"webhelp/chatgpt_review"/review_id
        paths += [review/name for name in ("manifest.json","prompt.md","DELIVERY_ATTEMPT.json",
                  "ANSWER_CAPTURE_RAW.json","capture.json","response.md","LOCAL_REVIEW.md","UI_RESPONSE_RETRY_001.json")
                  if (review/name).is_file()]
    # This exact small tar contains only recovered cohort JSON metadata, not
    # trajectories, arrays, credentials, model weights or a Python environment.
    metadata=ROOT/"reports/pusht_round2_20261020_v1/TERMINAL_METADATA_20261021.tar"
    if metadata.is_file():
        paths.append(metadata)
    paths.append(ROOT/"tests/test_pool_a160_finite.py")
    paths.append(ROOT/"tests/test_pool_training_admission.py")
    paths.append(ROOT/"tests/test_saved_timing_native.py")
    paths.append(ROOT/"tests/test_saved_timing_native_flow.py")
    paths.append(ROOT/"tests/test_saved_timing_lifecycle.py")
    paths.append(ROOT/"tests/test_drive_cli_failure.py")
    extra_authority=ROOT/"plans/pusht_pool_a160_20261021_v1/timing_attempt002"
    if extra_authority.exists():
        paths += [p for p in extra_authority.iterdir() if p.is_file() and p.suffix in {'.json','.md'}]
    pool_history=ROOT/"reports/pusht_pool_a160_20261021_v1/handoff_history"
    if pool_history.exists():
        paths += list(pool_history.glob('*.md'))
    reviewed=ROOT/"reports/pusht_pool_a160_20261021_v1/reviewed_revision001"
    if reviewed.exists():
        paths += [p for p in reviewed.iterdir() if p.is_file() and p.suffix in {'.py','.json','.md'}]
    reviewed2=ROOT/"reports/pusht_pool_a160_20261021_v1/reviewed_revision002"
    if reviewed2.exists():
        paths += [p for p in reviewed2.iterdir() if p.is_file() and p.suffix in {'.py','.json','.md'}]
    attempt2=ROOT/"reports/pusht_pool_a160_20261021_v1/attempt002"
    if attempt2.exists():
        paths += [p for p in attempt2.rglob('*') if p.is_file() and p.suffix in {'.json','.md'}]
        paths += list((attempt2/'saved_timing_revision001').glob('*.py'))
        paths += list((attempt2/'saved_timing_revision002').glob('*.py'))
        paths += list((attempt2/'timing_lifecycle/reviewed_revision001').glob('*.py'))
        paths += list((attempt2/'timing_lifecycle/reviewed_revision001').glob('*.ps1'))
    entries = {p.relative_to(ROOT).as_posix(): p.read_bytes() for p in paths}
    # Includes two already-backed-up source/metadata tars (4.2 MiB) plus
    # small immutable terminal receipts. This is a Git payload cap only.
    assert sum(map(len, entries.values())) < 8*1024**2
    assert all("/.runtime/" not in "/"+name and "/private/" not in name for name in entries)
    original_ops = (ROOT / ".ops/PROJECT.md").read_bytes()
    marker = b"## Colab CLI connection (2026-10-20)"
    start = original_ops.index(marker)
    end = original_ops.find(b"\n## ", start + len(marker))
    section = original_ops[start:] if end < 0 else original_ops[start:end]
    old_ops = command("git", "show", parent + ":.ops/PROJECT.md")
    if marker in old_ops:
        first = old_ops.index(marker)
        last = old_ops.find(b"\n## ", first + len(marker))
        old_ops = old_ops[:first] + (b"" if last < 0 else old_ops[last:])
    # Replace only this mainline's summary before the first other-owner section.
    boundary=b"## Branch02 CubeLift"
    local_boundary=original_ops.index(boundary)
    parent_boundary=old_ops.find(boundary)
    if parent_boundary<0:
        # This exact backup branch predates the other branch headings. Preserve
        # all of its old handoff verbatim as historical context; do not copy
        # unrelated owners' dirty working summaries into this checkpoint.
        inherited=b"## Historical parent handoff (read-only; superseded for mainline)\n\n"+old_ops
    else:
        inherited=old_ops[parent_boundary:]
    entries[".ops/PROJECT.md"] = (original_ops[:local_boundary] + inherited.rstrip()
                                  + b"\n\n" + section + b"\n")
    temporary_index = ROOT / ".runtime" / ("colab_cli_index_" + uuid.uuid4().hex)
    env = dict(os.environ, GIT_INDEX_FILE=str(temporary_index))
    try:
        git("read-tree", parent, env=env)
        for name, content in entries.items():
            blob = git("hash-object", "-w", "--stdin", data=content)
            git("update-index", "--add", "--cacheinfo", "100644," + blob + "," + name, env=env)
        tree = git("write-tree", env=env)
        commit = git("commit-tree", tree, "-p", parent,
                     data=b"Checkpoint mainline-only Colab CLI connection and deployment evidence\n")
        assert set(git("diff-tree", "--no-commit-id", "--name-only", "-r", commit).splitlines()) <= set(entries)
        for name, content in entries.items():
            assert command("git", "show", commit + ":" + name) == content
        assert git("rev-parse", "HEAD") == head and sha(index.read_bytes()) == index_sha
        git("push", "origin", commit + ":refs/heads/" + BRANCH)
        observed = git("ls-remote", "origin", "refs/heads/" + BRANCH).split()[0]
        assert observed == commit
        assert git("rev-parse", "HEAD") == head and sha(index.read_bytes()) == index_sha
        current_ops = (ROOT / ".ops/PROJECT.md").read_bytes()
        # Other task owners legitimately update their own sections while this
        # backup runs. Only this mainline's captured prefix must stay fixed.
        assert current_ops[:current_ops.index(boundary)] == original_ops[:local_boundary]
        receipt = dict(status="VERIFIED_PRIVATE_SOURCE_CHECKPOINT", branch=BRANCH, commit=commit,
                       remote_sha=observed, shared_head_unchanged=True, shared_index_unchanged=True,
                       captured_mainline_handoff_unchanged=True,
                       other_owner_handoff_updates_allowed=True,
                       files_sha256={name: sha(content) for name, content in entries.items()},
                       excluded="Credentials, private sessions/history/logs, venv, raw data and weights",
                       authorization="User project automatic checkpoint/backup instructions")
        (report / ("BACKUP_" + commit[:12] + ".json")).write_text(json.dumps(receipt, indent=2) + "\n")
        print(json.dumps({key: receipt[key] for key in ("status", "branch", "commit", "remote_sha")}))
    finally:
        temporary_index.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
