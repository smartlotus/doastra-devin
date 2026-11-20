"""Explicit whitelist export. It never chooses episodes or substitutes old datasets."""
import argparse
from pathlib import Path
import shutil
import tarfile
from .manifest import atomic, digest, inside, read, relative, sha, verify
from .dataset_adapter import check_stats, validate_selection


def build(draft_path, output):
    draft_path, output = Path(draft_path), Path(output)
    if output.exists() or output.with_suffix(".tar").exists():
        raise FileExistsError("Choose a new output; existing bundles are immutable")
    m = read(draft_path)
    if m["status"] not in ("INPUT_FROZEN", "BUDGET_FROZEN"):
        raise ValueError("Freeze input selection before export")
    validate_selection(m)
    output.mkdir(parents=True)
    assets = []
    seen = set()
    for a in m["assets"]:
        rel = a["relative_path"]
        relative(rel)
        if rel in seen or rel == "manifest.json":
            raise ValueError("Duplicate/self asset")
        seen.add(rel)
        source = Path(a["source_locator"])
        if not source.is_absolute() or source.is_symlink() or not source.is_file():
            raise ValueError("Explicit regular absolute source required")
        if source.stat().st_size != a["size_bytes"] or sha(source) != a["sha256"]:
            raise ValueError("Frozen whitelist source drift: " + str(source))
        if not a.get("provenance") or not a.get("license"):
            raise ValueError("Source provenance/license required")
        dest = inside(output, rel)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, dest)
        if sha(dest) != a["sha256"]:
            raise ValueError("Export copy mismatch")
        assets.append(a)
    m["assets"] = assets
    m["contract_id"] = digest({k:v for k,v in m.items() if k != "contract_id"})
    atomic(output/"manifest.json", m)
    verify(output)
    check_stats(output, m)
    refs = [m["runtime"]["act_config"], m["runtime"]["backbone"], m["runtime"]["dependency_lock"]]
    refs.extend(r["provenance_asset"] for r in m["episodes"])
    refs.extend(p for r in m["episodes"] for p in r["arrays"].values())
    if not set(refs) <= seen:
        raise ValueError("Execution/provenance file is outside whitelist")
    code = {str(p.relative_to(Path(__file__).parent.parent)).replace("\\","/"):sha(p)
            for p in Path(__file__).parent.glob("*.py")}
    expected = {a["relative_path"]:a["sha256"] for a in assets}
    if any(expected.get(k) != v for k,v in code.items()):
        raise ValueError("Export must include the exact worker package")
    archive = output.with_suffix(".tar")
    with tarfile.open(archive, "x") as tf:
        for p in sorted(output.rglob("*")):
            if p.is_file():
                tf.add(p, arcname=p.relative_to(output).as_posix(), recursive=False)
    atomic(output.parent/(archive.name+".receipt.json"), dict(archive=archive.name, sha256=sha(archive),
           bytes=archive.stat().st_size, contract_id=m["contract_id"]))
    archive.with_name(archive.name+".sha256").write_text(sha(archive)+"  "+archive.name+"\n",encoding="utf8")
    return archive


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--draft",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    print(build(a.draft,a.output))


if __name__ == "__main__":
    main()

