"""Export reviewed source scopes into a fresh checkout without importing Git history."""

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import subprocess


ROOT_BASE = "c84d74b1035c8ef5b060b438d0ee1c5d3f6a3c94"
SOURCE_REPO = "https://github.com/smartlotus/doastraforgpt"
BASE_SCOPES = (
    "src", "scripts", "research", "tests", "tools", "operations", "configs", "extensions",
    "docs", "plans", "papers", "plugins", "deliverables",
)
OVERLAYS = (
    ("ab_a_native_env", "203f5abc8bc608c79c2d8e09f73cdd86dc7a17b2",
     ("research/ab_a", "tests/ab_a", "plans/ab_a")),
    ("ab_a_archive_workflow", "7dd8f4458194a0fe1fd7fb605a145ae4d5690739",
     ("research/ab_a", "tests/ab_a", "plans/ab_a")),
    ("ab_a_next_20261112", "f6d709febfd290ef6d002158ab3664a6302eb1cd",
     ("research/ab_a", "research/ab_a_next", "tests/ab_a", "tests/ab_a_next",
      "plans/ab_a", "plans/20261112_ab_a_next")),
    ("ops_ab_b", "7f0a6abdb598635dbe76246a949198fe103118f2",
     ("research/ab_b", "tests/ab_b", "plans/ab_b")),
    ("ops_ab_b_b02a", "eaa4584cbad00d376fdcd870383ae1b8320be5dd",
     ("research/ab_b", "tests/ab_b", "plans/ab_b")),
    ("ops_ab_b_bottleneck", "886e26ccbc4195d401a87f5be38727d8edaecf6d",
     ("research/ab_b", "tests/ab_b", "plans/ab_b")),
    ("ops_recovery_plan_20261118", "302c4b7cee60fd6b47e18ea412c87e560de5ad93",
     ("plans/20261118_recovery_execution",)),
    ("paper18", "b9e3c0af43b83adefbf7d6c657738c34bb519bea",
     ("papers/20261031_component_attainment_rss2027/revision_20261118",)),
    ("kaggle_skill_20261114", "ae528314f4ab5d656ce5272dbfaf916763e7caef",
     (".agents/skills/cloud-direct-write",)),
    ("ops_kaggle_skill_20261114", "6aabdbeeb1f75276ef1494810d08f9cd0966e9b9",
     (".agents/skills/doastra-research/references/kaggle-operations.md",
      ".agents/skills/doastra-research/references/runtime-capabilities.md")),
    ("w", "f11a293ddf89c9a29e053146b0847f82e1b4f4f4",
     (".agents/skills/doastra-scientific-discovery",)),
)
REPORT_CODE = (
    (ROOT_BASE, ("reports/three_lines_completion_20261104/act", "reports/colab_cli_20261020")),
    ("f6d709febfd290ef6d002158ab3664a6302eb1cd", ("reports/ab_a_next",)),
    ("886e26ccbc4195d401a87f5be38727d8edaecf6d", ("reports/ab_b",)),
)

SKILLS = (
    "cloud-direct-write", "doastra-cloud-research", "doastra-colab", "doastra-multichat",
    "doastra-research", "doastra-scientific-discovery", "doastra-web-review",
    "evidence-research-workflow",
)
EXTENSIONS = frozenset(
    ".py .json .jsonl .toml .yaml .yml .ini .cfg .xml .txt .md .rst .sh "
    ".ps1 .bat .vbs .tex .bib .csv .tsv .png .jpg .jpeg .svg .html .js .cjs "
    ".mjs .cs .csproj .ipynb .lock .sha256 .cff .pdf .typ .h .c .cpp".split()
)
BLOCKED_COMPONENTS = frozenset(
    (".git", ".runtime", ".cache", ".venv", ".ipynb_checkpoints", "venv", "node_modules",
     "__pycache__", "render_profile", "browser_profile", "chrome_profile", "checkpoints",
     "model_assets", "wheelhouse", "site-packages", "cookies", "local_storage", "old")
)
PATH_SECRET = re.compile(
    r"(^|[._-])(credentials?|cookies?|tokens?|client_secret|authorized_user|service_account|"
    r"session_secret|kaggle\.json|oauth_cache|oauth_state)([._-]|$)", re.I
)
MAX_BYTES = 1_500_000
CURVE_ARCHIVE = "extensions/manipulation_lab/curve-archive"
IGNORE_FILENAMES = {".gitignore", ".gitattributes"}


def git(root, *args):
    return subprocess.run(["git", "-c", "core.longpaths=true", "-C", str(root), *args], check=True, stdout=subprocess.PIPE).stdout


def admitted(path, size):
    p = PurePosixPath(path)
    if (
        size > MAX_BYTES
        or any(part.casefold() in BLOCKED_COMPONENTS or part.startswith(".runtime_") for part in p.parts)
        or PATH_SECRET.search(p.name)
        or path.startswith(CURVE_ARCHIVE)
        or "/__MACOSX/" in path
        or p.name.startswith(".env")
    ):
        return False
    if any(part in ("runs", "data", "datasets", "cache", "artifacts") for part in p.parts[:-1]):
        return False
    if path.endswith("/.gitattributes"):
        return False
    if path.startswith("papers/"):
        if any(part.startswith(("rendered", "visual_review", "render_check")) for part in p.parts[:-1]):
            return False
        if p.suffix.lower() in (".png", ".jpeg", ".jpg", ".pdf"):
            active = {
                "20260922_nature_structure", "20261105_strong_model_comparison",
                "20261031_component_attainment_rss2027",
            }
            if p.parts[1] not in active or size > 1_200_000:
                return False
    if path.startswith("plans/") and any(part.startswith("source_snapshot") for part in p.parts[:-1]):
        if not path.startswith(("plans/20261112_ab_a_next/", "plans/20261118_recovery_execution/")):
            return False
    if path.startswith("extensions/manipulation_lab/reports/"):
        if p.suffix.lower() not in (".md", ".py") and not re.match(
            r"(?i)(README|FINAL|CLOSEOUT|ACCEPTANCE|EVIDENCE|SUMMARY|RESULT|MANIFEST)", p.name
        ):
            return False
        if size > 250_000:
            return False
    if path.startswith("webhelp/doastraforgpt_round2_colab_"):
        if p.suffix.lower() in (".json", ".jsonl", ".csv", ".tsv") and (
            size > 64_000 or re.search(r"(?i)(progress|events|heartbeats|timeseries|trace|ledger)", p.name)
        ):
            return False
    return p.suffix.lower() in EXTENSIONS or p.name in IGNORE_FILENAMES


def tree(source, ref, paths, entries):
    rows = git(source, "ls-tree", "-rlz", ref, "--", *paths).split(b"\0")
    for row in filter(None, rows):
        metadata, name = row.decode().split("\t", 1)
        mode, kind, blob, size = metadata.split()
        if kind != "blob" or mode not in ("100644", "100755"):
            continue
        if admitted(name, int(size)):
            entries[name] = ("git", ref, blob, None, mode == "100755")


def snapshots(source, entries, paths, source_tag):
    for path in paths:
        file = source / path
        if not file.is_file() or file.is_symlink():
            continue
        if admitted(path, file.stat().st_size):
            entries[path] = ("snapshot", source_tag, None, file, file.suffix == ".sh")


def secret_findings(payload):
    """Identify credential-shaped literals; print classes, never matched tokens."""
    rules = (
        ("private key PEM", rb"-----BEGIN (?:RSA |EC |OPENSSH |DSA )?PRIVATE KEY-----"),
        ("GitHub token", rb"\b(?:gh[pousr]_[A-Za-z0-9]{25,}|github_pat_[A-Za-z0-9_]{35,})\b"),
        ("Google token", rb"\b(?:ya29\.[A-Za-z0-9_-]{25,}|AIza[A-Za-z0-9_-]{35}|1//[A-Za-z0-9_-]{25,})\b"),
        ("Google secret", rb"\bGOCSPX-[A-Za-z0-9_-]{20,}\b"),
        ("Colab authentication", rb"\bcolab_[A-Za-z0-9]{30,}\b"),
        ("Kaggle API token", rb"\bKGAT_[A-Za-z0-9_-]{25,}\b"),
        ("hosted service token", rb"\b(?:hf_[A-Za-z0-9]{28,}|xox[baprs]-[A-Za-z0-9-]{20,}|sk-(?:proj-)?[A-Za-z0-9_-]{30,}|AKIA[A-Z0-9]{16})\b"),
        ("literal account credential", rb"[\x22\x27](?:refresh_token|access_token|client_secret|password|api_key|private_key)[\x22\x27]\s*:\s*[\x22\x27][A-Za-z0-9/+_=.-]{24,}[\x22\x27]"),
        ("literal authorization", rb"(?i)Bearer\s+[A-Za-z0-9/+_=.-]{25,}"),
        ("authenticated URL", rb"https?://[^\s/:\x22\x27]+:[^\s/@\x22\x27]+@"),
        ("Jupyter URL token", rb"(?i)[?&]token=[A-Za-z0-9_-]{24,}\b"),
    )
    return [name for name, expression in rules if re.search(expression, payload)]


def materialize(source, output, entries):
    cat = subprocess.Popen(
        ["git", "-C", str(source), "cat-file", "--batch"], stdin=subprocess.PIPE, stdout=subprocess.PIPE
    )
    manifests = []
    omitted = []
    try:
        for path, (kind, ref, blob, file, executable) in sorted(entries.items()):
            if kind == "git":
                cat.stdin.write(blob.encode() + b"\n")
                cat.stdin.flush()
                header = cat.stdout.readline().split()
                if len(header) != 3 or header[1] != b"blob":
                    raise ValueError(f"Git blob is unavailable for {path}")
                payload = cat.stdout.read(int(header[2]))
                if cat.stdout.read(1) != b"\n":
                    raise ValueError(f"Truncated Git blob for {path}")
            else:
                payload = file.read_bytes()
            findings = secret_findings(payload)
            if findings or payload.startswith(b"version https://git-lfs.github.com/spec/v1"):
                omitted.append({"path": path, "reasons": findings or ["Git LFS pointer"]})
                continue
            destination = output / path
            if destination.exists() and destination.read_bytes() != payload:
                raise ValueError(f"Output already contains a different file: {path}")
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(payload)
            if executable:
                destination.chmod(0o755)
            manifests.append({
                "path": path, "bytes": len(payload), "sha256": hashlib.sha256(payload).hexdigest(),
                "source": ref, "kind": kind,
            })
    finally:
        cat.stdin.close()
        cat.stdout.close()
        if cat.wait():
            raise ValueError("git cat-file failed")
    return manifests, omitted


def report_notebook_small(source, entry):
    return int(git(source, "cat-file", "-s", entry[2])) <= 100_000


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Original project checkout")
    parser.add_argument("--output", type=Path, required=True, help="Fresh, dedicated output directory")
    parser.add_argument("--ops-skill", type=Path, help="Optional DoAstra-owned operations skill directory")
    args = parser.parse_args()
    source = args.source.resolve()
    output = args.output.resolve()
    if source == output or output.exists() and (output / "devin" / "SOURCE_MAP.json").exists():
        parser.error("use a fresh directory for each source export")

    entries = {}
    tree(source, ROOT_BASE, (*BASE_SCOPES, ".ops/tools/ops.py", "*.bat"), entries)
    local_scopes = (*BASE_SCOPES, "webhelp/AB_Research_Program_20261107")
    for flagset in (("--modified",), ("--others", "--exclude-standard")):
        names = git(source, "ls-files", "-z", *flagset, "--", *local_scopes).decode().split("\0")
        snapshots(source, entries, filter(None, names), f"working-tree@{ROOT_BASE}")
    snapshots(source, entries, (
        "plans/RESEARCH_TRACKS.json", "plans/project_realignment_20261021/CURRENT_DISPATCH.md",
        "docs/SINGLE_CONVERSATION_WORKFLOW.md",
    ), f"working-tree@{ROOT_BASE}")
    # The historical B1 deployment source survives in the project evidence archive.
    archived = next(iter(sorted(source.glob("deliverables/paper-evidence-20261020/evidence/webhelp/*/*/05_colab_deployment"))), None)
    if archived:
        for file in archived.rglob("*"):
            if file.is_file() and not file.is_symlink():
                relative = file.relative_to(archived.parent.parent.parent)
                path = PurePosixPath("webhelp", *relative.parts).as_posix()
                if admitted(path, file.stat().st_size):
                    entries[path] = ("snapshot", "paper-evidence-20261020 mirror", None, file, False)

    for ref, scopes in REPORT_CODE:
        report_entries = {}
        tree(source, ref, scopes, report_entries)
        entries.update({
            path: entry for path, entry in report_entries.items()
            if PurePosixPath(path).suffix in (".py", ".sh", ".ps1")
            or (path.endswith(".ipynb") and report_notebook_small(source, entry))
        })

    for scope in SKILLS:
        start = source / ".agents" / "skills" / scope
        paths = (p.relative_to(source).as_posix() for p in start.rglob("*") if p.is_file())
        snapshots(source, entries, paths, f"project-skill-working-tree@{ROOT_BASE}")
    for worktree, ref, scopes in OVERLAYS:
        tree(source, ref, scopes, entries)
    if args.ops_skill:
        for file in args.ops_skill.rglob("*"):
            if file.is_file() and not file.is_symlink():
                path = ".agents/skills/doastra-ops/" + file.relative_to(args.ops_skill).as_posix()
                if admitted(path, file.stat().st_size):
                    entries[path] = ("snapshot", "DoAstra-owned portable operations reference", None, file, False)

    manifests, omitted = materialize(source, output, entries)
    manifest = {
        "schema_version": 1,
        "historical_repository": SOURCE_REPO,
        "root_source_sha": ROOT_BASE,
        "scoped_overlays": [
            {"worktree": worktree, "sha": ref, "paths": list(paths)} for worktree, ref, paths in OVERLAYS
        ],
        "source_files": manifests,
        "report_code_overlays": [{"sha": ref, "paths": list(scopes)} for ref, scopes in REPORT_CODE],
        "skipped_credential_shape_or_lfs": omitted,
    }
    destination = output / "devin" / "SOURCE_MAP.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"files": len(manifests), "bytes": sum(row["bytes"] for row in manifests), "scan_exclusions": len(omitted)}))


if __name__ == "__main__":
    main()
