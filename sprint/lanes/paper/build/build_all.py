"""W1 build driver: regenerate every manuscript number, table and figure from merged data.

One command rebuilds the whole diagnosis section:

    python3 -B sprint/lanes/paper/build/build_all.py

Inputs (all read-only, all on `main`):
  sprint/data/historical_checkpoint_episodes.jsonl.gz   legacy 3,820-rollout pack
  sprint/lanes/pub/rows/*.jsonl.gz                      P3+ public-benchmark rows   (pending)
  sprint/lanes/arm/rows/*.jsonl.gz                      S3+ arm-platform rows        (pending)

Outputs (inside sprint/lanes/paper/):
  manuscript/figs/fig_*.{pdf,png}        manuscript figures (vector PDF + raster preview)
  manuscript/tables/*.tex                LaTeX fragments \input by main.tex
  manuscript/numbers.json                machine-readable copy of every emitted number
  build/data_manifest.json               what was found / what is still missing

Nothing is hand-edited into the manuscript: every number is written by this script.
All metrics come from sprint/lib/goalmetrics.py.
"""
from __future__ import annotations

import gzip
import hashlib
import importlib.util
import json
import math
import sys
from pathlib import Path

LANE = Path(__file__).resolve().parents[1]
ROOT = LANE.parents[2]
sys.path.insert(0, str(ROOT))
from sprint.lib import goalmetrics as gm  # noqa: E402

PACK = ROOT / "sprint/data/historical_checkpoint_episodes.jsonl.gz"
PACK_SHA256 = "e2fe0ecbe5e9ada1c18cf202bb28324e59d5b5ae7eeda3870178b6f50dde0b80"
STAGES = ("scan", "confirmation", "local_confirmation")
FIGS = LANE / "manuscript/figs"
TABLES = LANE / "manuscript/tables"
OUT_JSON = LANE / "manuscript/numbers.json"
MANIFEST = LANE / "build/data_manifest.json"

# Reuse the reviewed E1 figure code verbatim (it writes under its own dirs; we retarget it).
spec = importlib.util.spec_from_file_location(
    "make_figures_e1", ROOT / "sprint/lanes/evid/make_figures_e1.py")
e1 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(e1)
e1.OUT_FIG = FIGS
e1.OUT_REP = TABLES


def load_pack():
    raw = PACK.read_bytes()
    if hashlib.sha256(raw).hexdigest() != PACK_SHA256:
        raise SystemExit("packed evidence changed")
    return [json.loads(l) for l in gzip.decompress(raw).splitlines()]


def find_rows(subdir):
    d = ROOT / "sprint/lanes" / subdir / "rows"
    if not d.exists():
        return []
    return sorted(d.glob("*.jsonl.gz"))


def pct(x):
    return f"{100 * x:.1f}"


def write(name, text):
    TABLES.mkdir(exist_ok=True)
    (TABLES / name).write_text(text)
    print("wrote", name)


def tbl_legacy_success(rows, numbers):
    """Main diagnosis table: success rate per policy x kind x magnitude (legacy pack)."""
    policies = (("act_a2", "ACT (TE)"), ("diffusion", "Diffusion"))
    kinds = (("object", "object"), ("target", "goal"), ("joint", "joint"))
    mms = (0, 10, 20, 40)
    lines = [r"\begin{tabular}{ll" + "r" * len(mms) + "}", r"\toprule",
             r"Policy & Shift & " + " & ".join(f"{m}\,mm" for m in mms) + r" \\",
             r"\midrule"]
    numbers["legacy_success"] = []
    for pol, pname in policies:
        for kind, kname in kinds:
            cells = []
            for mm in mms:
                sel_kind = "home" if mm == 0 else kind
                cell = e1.cell_stats(rows, pol, sel_kind, mm)
                cells.append(pct(cell["success_rate"]) + r"\%"
                             if cell["n"] else "--")
                numbers["legacy_success"].append(
                    {"policy": pol, "kind": sel_kind, "mm": mm, "n": cell["n"],
                     "success": cell["success"], "rate": cell["success_rate"]})
            lines.append(f"{pname} & {kname} & " + " & ".join(cells) + r" \\")
        lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}", ""]
    write("diag_legacy_success.tex", "\n".join(lines))


def tbl_overlap_bias(rows, numbers):
    """E2 finding: share of 20mm 'successes' that land in the tolerance overlap."""
    lines = [r"\begin{tabular}{lrr}", r"\toprule",
             r"Policy & successes & in overlap (\texttt{both}) \\", r"\midrule"]
    numbers["overlap_20mm"] = []
    for pol, pname in (("act_a2", "ACT (TE)"), ("diffusion", "Diffusion"),
                       ("act_a0", "ACT (chunks)")):
        for kind, kname in (("target", "goal"), ("joint", "joint")):
            cell = e1.cell_stats(rows, pol, kind, 20)
            succ, both = cell["success"], cell["both"]
            share = both / succ if succ else float("nan")
            numbers["overlap_20mm"].append(
                {"policy": pol, "kind": kind, "n": cell["n"], "success": succ,
                 "both": both, "share": share})
            lines.append(f"{pname} ({kname}) & {succ} & {pct(share)}\\% \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", ""]
    write("diag_overlap_bias.tex", "\n".join(lines))


def tbl_follow_40(rows, numbers):
    """At 40mm (zero overlap): follow/stale/other split - the clean diagnosis cell."""
    lines = [r"\begin{tabular}{lrrrr}", r"\toprule",
             r"Policy & $n$ & follow & stale & other \\", r"\midrule"]
    numbers["classes_40mm"] = []
    for pol, pname in (("act_a2", "ACT (TE)"), ("diffusion", "Diffusion")):
        for kind, kname in (("target", "goal"), ("joint", "joint")):
            cell = e1.cell_stats(rows, pol, kind, 40)
            vals = {c: pct(cell[c + "_pct"]) for c in gm.CLASSES}
            numbers["classes_40mm"].append(
                {"policy": pol, "kind": kind, "n": cell["n"],
                 **{c: cell[c] for c in gm.CLASSES}})
            lines.append(f"{pname} ({kname}) & {cell['n']} & {vals['follow']}\\% "
                         f"& {vals['stale']}\\% & {vals['other']}\\% \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", ""]
    write("diag_classes_40.tex", "\n".join(lines))


def overlap_share(d_mm, tol_mm=15.0):
    """Area share of two radius-tol discs' overlap, as a fraction of one disc.
    Analytic circle-circle intersection (geometry constant, not a metric)."""
    d, r = float(d_mm), float(tol_mm)
    if d >= 2 * r:
        return 0.0
    if d == 0:
        return 1.0
    inter = (2 * r * r * math.acos(d / (2 * r))
             - 0.5 * d * math.sqrt(4 * r * r - d * d))
    return inter / (math.pi * r * r)


def tbl_numbers_tex(rows, numbers):
    """Emit manuscript/tables/numbers.tex: \\newcommand macros for every number
    that appears in prose, so no result value is hand-typed into main.tex."""
    out = ["% GENERATED by build_all.py - do not hand-edit.",
           "% Every number used in manuscript prose comes from this file.", ""]
    m = {}

    def macro(name, value):
        out.append(r"\newcommand{\%s}{%s}" % (name, value))
        m[name] = value

    # Tolerance-disc overlap shares (geometry, not data). Macro names may not
    # contain digits, so magnitudes are spelled out.
    spell = {10: "Ten", 20: "Twenty", 40: "Forty"}
    for mm in (10, 20, 40):
        macro(f"OverlapShare{spell[mm]}", f"{100 * overlap_share(mm):.1f}")

    # 40mm follow rates per policy x kind (disjoint discs: unambiguous).
    for pol, tag in (("act_a2", "Act"), ("diffusion", "Diff")):
        for kind, ktag in (("target", "Goal"), ("joint", "Joint")):
            cell = e1.cell_stats(rows, pol, kind, 40)
            macro(f"Follow{tag}{ktag}Forty", pct(cell["follow_pct"]))
            numbers.setdefault("prose_macros", {})[
                f"Follow{tag}{ktag}Forty"] = cell["follow_pct"]

    # 20mm overlap share of nominal successes, per policy x kind.
    for pol, tag in (("act_a2", "Act"), ("diffusion", "Diff"),
                     ("act_a0", "ActChunks")):
        for kind, ktag in (("target", "Goal"), ("joint", "Joint")):
            cell = e1.cell_stats(rows, pol, kind, 20)
            share = cell["both"] / cell["success"] if cell["success"] else float("nan")
            macro(f"BothShare{tag}{ktag}Twenty", pct(share))
            numbers["prose_macros"][f"BothShare{tag}{ktag}Twenty"] = share

    out.append("")
    write("numbers.tex", "\n".join(out))
    numbers["prose_macros"].update({f"OverlapShare{spell[m_]}": overlap_share(m_)
                                    for m_ in (10, 20, 40)})


def tbl_pending(name, caption, numbers, key):
    """Placeholder table emitted while the upstream lane has not merged rows yet."""
    numbers[key] = {"status": "pending", "reason": "upstream rows not yet on main"}
    write(name, (r"\Pending\ \emph{(table regenerates automatically once "
                 r"sprint/lanes/*/rows data lands)}" + "\n"))


def figs(rows, numbers):
    """Re-run the reviewed E1 figures into manuscript/figs with paper filenames."""
    report = {"fig_a": [], "fig_b": [], "fig_c": [], "fig_s": []}
    e1.fig_a(rows, report)
    e1.fig_b(rows, report)
    e1.fig_c(rows, report)
    e1.fig_s(rows, report)
    numbers["figures"] = report


def main():
    rows = [r for r in load_pack() if r["stage"] in STAGES]
    numbers = {"pack_sha256": PACK_SHA256, "rows": len(rows),
               "criterion": "legacy first-hit; hit_home from terminal pose"}
    FIGS.mkdir(exist_ok=True)
    tbl_legacy_success(rows, numbers)
    tbl_overlap_bias(rows, numbers)
    tbl_follow_40(rows, numbers)
    tbl_numbers_tex(rows, numbers)
    figs(rows, numbers)

    manifest = {"historical_pack": {"path": str(PACK.relative_to(ROOT)),
                                    "sha256": PACK_SHA256, "rows": len(rows)}}
    for lane, pkg in (("pub", "P3"), ("arm", "S3")):
        found = find_rows(lane)
        manifest[lane] = {"rows_files": [str(p.relative_to(ROOT)) for p in found]}
        if found:
            numbers[f"{lane}_rows"] = {"files": len(found)}
            # TODO(W1-final): emit the pub/arm diagnosis tables from these rows
            # via gm.sprint_flags + gm.decompose once files land.
        else:
            tbl_pending(f"diag_{lane}.tex", pkg, numbers, f"{lane}_diagnosis")
    numbers["build_ok"] = True
    MANIFEST.write_text(json.dumps(manifest, indent=1) + "\n")
    OUT_JSON.write_text(json.dumps(numbers, indent=1) + "\n")
    print("wrote", OUT_JSON.relative_to(ROOT))
    print("wrote", MANIFEST.relative_to(ROOT))


if __name__ == "__main__":
    main()
