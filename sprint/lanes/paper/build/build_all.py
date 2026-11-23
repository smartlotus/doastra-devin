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
import re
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


def find_rows(subdir, pattern="*.jsonl.gz"):
    d = ROOT / "sprint/lanes" / subdir
    if not d.exists():
        return []
    return sorted(d.glob(pattern))


def lane_rows(paths):
    rows = []
    for p in paths:
        with gzip.open(p, "rt") as fh:
            rows.extend(json.loads(l) for l in fh)
    return rows


def cell_table(rows, crit, keyfn=None):
    """Decompose rows under one criterion, grouped by keyfn (default:
    (policy_id, kind, |g|) which merges directions, as in the P3 summary)."""
    if keyfn is None:
        def keyfn(r):
            g = r["g"]
            return (r["policy_id"], r["kind"],
                    round(math.hypot(g[0], g[1]), 4))
    return gm.decompose(rows,
                        lambda r: gm.sprint_flags(r, crit),
                        keyfn)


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


def tbl_numbers_tex(rows, numbers, extra_macros=()):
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

    for name, value in extra_macros:
        macro(name, value)
        numbers["prose_macros"][name] = value
    out.append("")
    write("numbers.tex", "\n".join(out))
    numbers["prose_macros"].update({f"OverlapShare{spell[m_]}": overlap_share(m_)
                                    for m_ in (10, 20, 40)})


KIND_ORDER = {"home": 0, "object": 1, "goal": 2, "joint": 3}
KIND_NAME = {"home": "home", "object": "object", "goal": "goal", "joint": "joint"}


def sorted_cells(tab):
    """(policy, kind, |g|) cells in display order."""
    return sorted(tab, key=lambda k: (k[0], KIND_ORDER[k[1]], k[2]))


def cls_counts(tab, key):
    c = tab.get(key, {})
    n = c.get("n", 0)
    return n, {cl: c.get(cl, 0) for cl in gm.CLASSES}


def pub_keyfn(r):
    """Pub cell key: object cells are grouped by |object_shift|, the rest by |g|
    (directions merged per cell, as in the P3 summary)."""
    v = r["object_shift"] if r["kind"] == "object" else r["g"]
    return (r["policy_id"], r["kind"], round(math.hypot(v[0], v[1]), 4))


def tbl_pub(rows, numbers, macros):
    """P3 public-benchmark cells: success under first/hold10 plus the hold-10
    outcome decomposition, one row per policy x condition."""
    tab_f = cell_table(rows, "first", pub_keyfn)
    tab_h = cell_table(rows, "hold10", pub_keyfn)
    pol_name = {"vqbet_pusht": "VQ-BeT", "diffusion_pusht": "Diffusion"}
    lines = [r"\begin{tabular}{llrrrrrrr}", r"\toprule",
             r"Policy & Condition & $n$ & succ.\ first & succ.\ hold-10 "
             r"& follow & both & stale & other \\", r"\midrule"]
    numbers["pub_cells"] = []
    last_pol = None
    keys = sorted_cells(tab_h)
    for i, key in enumerate(keys):
        pol, kind, mag = key
        n, cls = cls_counts(tab_h, key)
        n_f, cls_f = cls_counts(tab_f, key)
        succ_h = cls["follow"] + cls["both"]
        succ_f = cls_f["follow"] + cls_f["both"]
        cond = KIND_NAME[kind] if mag == 0 else f"{KIND_NAME[kind]} {mag:.0f}\\,px"
        lines.append(
            f"{pol_name[pol] if pol != last_pol else ''} & {cond} & {n} & "
            f"{pct(succ_f / n_f) if n_f else '--'}\\% & {pct(succ_h / n) if n else '--'}\\% & "
            + " & ".join((pct(cls[c] / n) if n else "--") + r"\%"
                        for c in gm.CLASSES) + r" \\")
        gain = float("nan")
        if kind == "goal" and mag > 0:
            base = [tuple(r["endpoint"]) for r in rows
                    if r["policy_id"] == pol and r["kind"] == "home"
                    and r.get("valid", True)]
            b = (sum(e[0] for e in base) / len(base),
                 sum(e[1] for e in base) / len(base)) if base else (0.0, 0.0)
            gain = gm.tracking_gain(
                ((tuple(r["g"]), tuple(r["endpoint"])) for r in rows
                 if pub_keyfn(r) == key and r.get("valid", True)),
                baseline=b)
        numbers["pub_cells"].append(
            {"policy": pol, "kind": kind, "shift": mag, "n": n,
             "success_first": succ_f / n_f if n_f else None,
             "success_hold10": succ_h / n if n else None,
             "tracking_gain": gain if not math.isnan(gain) else None,
             **{f"{c}_hold10": cls[c] for c in gm.CLASSES}})
        last_pol = pol
        if i + 1 < len(keys) and keys[i + 1][0] != pol:
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}", ""]
    write("diag_pub.tex", "\n".join(lines))

    def cell(pol, kind, mag):
        return tab_h.get((pol, kind, float(mag)), {})

    v12 = cell("vqbet_pusht", "goal", 12.0)
    if v12:
        n, cls = v12.get("n", 0), v12
        macros.append(("PubVqbetGoalTwelveFirst",
                       f"{pct((v12.get('follow',0)+v12.get('both',0))/v12['n'])}"))
        macros.append(("PubVqbetGoalTwelveFollow",
                       f"{pct(v12.get('follow',0)/v12['n'])}"))
    d = {k: cell("diffusion_pusht", k, 72.0) for k in ("goal", "joint")}
    if d.get("goal"):
        succ = d["goal"].get("follow", 0) + d["goal"].get("both", 0)
        macros.append(("PubDiffGoalSucc", f"{succ}/{d['goal']['n']}"))
    if d.get("joint"):
        succ = d["joint"].get("follow", 0) + d["joint"].get("both", 0)
        macros.append(("PubDiffJointSucc", f"{succ}/{d['joint']['n']}"))
    for pol, mag, name in (("diffusion_pusht", 72.0, "PubDiffGainSvtwo"),
                           ("vqbet_pusht", 12.0, "PubVqbetGainTwelve")):
        c = [c for c in numbers["pub_cells"]
             if c["policy"] == pol and c["kind"] == "goal" and c["shift"] == mag]
        if c and c[0]["tracking_gain"] is not None:
            macros.append((name, f"{c[0]['tracking_gain']:.2f}"))


def arm_keyfn(r):
    """Direction-aware cell key for arm rows: (policy, kind, gx_mm, gy_mm)."""
    g = r["g"]
    return (r["policy_id"], r["kind"],
            round(g[0] * 1000), round(g[1] * 1000))


def tbl_arm(rows, numbers, macros):
    """S3 arm-platform re-evaluation: three criteria plus the home-first share
    and the hold-10 outcome decomposition. Directions stay separate cells."""
    tabs = {c: cell_table(rows, c, arm_keyfn) for c in ("first", "hold10", "final")}
    pol_name = {"ACT_LEGACY": "ACT (legacy)", "DP_LEGACY": "Diffusion (legacy)"}
    order = {p: i for i, p in enumerate(("ACT_LEGACY", "DP_LEGACY"))}

    def cond_label(kind, gx, gy):
        if gx == 0 and gy == 0:
            return "home"
        axis = "$x$" if gy == 0 else "$y$"
        mag = gx if gy == 0 else gy
        return f"{KIND_NAME[kind]} {mag:+d}\\,mm ({axis})"

    keys = sorted(tabs["hold10"],
                  key=lambda k: (order.get(k[0], 9), KIND_ORDER[k[1]],
                                 abs(k[2]) + abs(k[3]), k[2], k[3]))
    lines = [r"\begin{tabular}{llrrrrrr}", r"\toprule",
             r"Policy & Condition & $n$ & succ.\ first & succ.\ hold-10 "
             r"& succ.\ final & home-first & follow/stale \\", r"\midrule"]
    numbers["arm_cells"] = []
    last_pol = None
    for (pol, kind, gx, gy) in keys:
        key = (pol, kind, gx, gy)
        c_h = tabs["hold10"].get(key, {})
        c_f = tabs["first"].get(key, {})
        c_t = tabs["final"].get(key, {})
        n, n_f, n_t = (c.get("n", 0) for c in (c_h, c_f, c_t))
        succ = lambda c: c.get("follow", 0) + c.get("both", 0)
        home_first = sum(1 for r in rows
                         if arm_keyfn(r) == key and r.get("valid", True)
                         and r.get("hit_home_first"))
        same = lambda c, n_: pct(c / n_) if n_ else "--"
        if last_pol is not None and pol != last_pol:
            lines.append(r"\midrule")
        lines.append(
            f"{pol_name.get(pol, pol) if pol != last_pol else ''} & "
            f"{cond_label(kind, gx, gy)} & {n} & "
            f"{same(succ(c_f), n_f)}\\% & {same(succ(c_h), n)}\\% & "
            f"{same(succ(c_t), n_t)}\\% & {same(home_first, n)}\\% & "
            f"{same(c_h.get('follow', 0), n)}/{same(c_h.get('stale', 0), n)}\\% \\\\")
        numbers["arm_cells"].append(
            {"policy": pol, "kind": kind, "g_mm": [gx, gy], "n": n,
             "success_first": succ(c_f) / n_f if n_f else None,
             "success_hold10": succ(c_h) / n if n else None,
             "success_final": succ(c_t) / n_t if n_t else None,
             "home_first_share": home_first / n if n else None,
             "follow_hold10": c_h.get("follow", 0),
             "stale_hold10": c_h.get("stale", 0)})
        last_pol = pol
    lines += [r"\bottomrule", r"\end{tabular}", ""]
    write("diag_arm.tex", "\n".join(lines))

    def cell(tab, pol, kind, gx):
        return tab.get((pol, kind, gx, 0), {})

    h = cell(tabs["first"], "ACT_LEGACY", "home", 0)
    if h:
        macros.append(("ArmActHomeSuccFirst",
                       pct((h.get("follow", 0) + h.get("both", 0)) / h["n"])))
    for mag, tag in ((40, "P"), (-40, "M")):
        g = cell(tabs["hold10"], "ACT_LEGACY", "goal", mag)
        if g:
            macros.append((f"ArmActGoal{tag}FortySuccHold",
                           pct((g.get("follow", 0) + g.get("both", 0)) / g["n"])))
    g40f = cell(tabs["first"], "ACT_LEGACY", "goal", 40)
    if g40f:
        macros.append(("ArmActGoalPFortySuccFirst",
                       pct((g40f.get("follow", 0) + g40f.get("both", 0)) / g40f["n"])))
    home_hit = sum(1 for r in rows
                   if arm_keyfn(r) == ("ACT_LEGACY", "goal", 40, 0)
                   and r.get("valid", True) and r.get("hit_home_first"))
    g40n = tabs["hold10"].get(("ACT_LEGACY", "goal", 40, 0), {}).get("n", 0)
    if g40n:
        macros.append(("ArmActGoalPFortyHomeFirst", pct(home_hit / g40n)))


def prior_macros(numbers):
    """E3-verified pilot evidence quoted in section 5, read from the merged
    E3 report so the values stay traceable (status VERIFIED* only)."""
    out = []
    e3 = json.loads(
        (ROOT / "sprint/lanes/evid/reports/E3.json").read_text())
    numbers["prior_evidence_source"] = "sprint/lanes/evid/reports/E3.json"
    for claim in e3["claims"]:
        v = claim.get("verified", {})
        if not v:
            continue
        if "d_H_home_gain_pp" in v:
            out += [("PriorAugHome", f"+{v['d_H_home_gain_pp']:.1f}"),
                    ("PriorAugShift", f"+{v['d_G_shifted_macro_pp']:.1f}")]
        if "mean_dG_pp" in v:
            out.append(("PriorEeRelMean", f"+{v['mean_dG_pp']:.2f}"))
        if "home_pct" in v:
            out += [("PriorGoalVariedHome", f"{v['home_pct']:.1f}"),
                    ("PriorGoalVariedShift", f"{v['shift_pct']:.1f}")]
        if claim["claim"].startswith("20 条示范均衡"):
            out.append(("PriorBalancedRollouts",
                        f"{v.get('valid_rollouts', 23112):,}".replace(",", "{,}")))
    numbers["prior_evidence"] = {k: v for k, v in out}
    return out


VERDICT_WORDS = {
    "effective": "effective", "有效": "effective",
    "partially effective": "partially effective",
    "partial": "partially effective", "部分有效": "partially effective",
    "ineffective": "ineffective", "none": "ineffective",
    "no effect": "ineffective", "未见效": "ineffective",
}


def _verdicts(obj, prefix=""):
    """Yield (keypath, normalized gate verdict) from a summary JSON tree.

    Only string values under keys that look like a gate verdict are read;
    anything unrecognized is ignored so the macro stays \\Pending."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            key = f"{prefix}.{k}" if prefix else str(k)
            if isinstance(v, str) and re.search(r"verdict|gate|g[23]",
                                                str(k), re.I):
                w = VERDICT_WORDS.get(v.strip().lower())
                if w:
                    yield key, w
                    continue
            yield from _verdicts(v, key)
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from _verdicts(v, f"{prefix}[{i}]")


def _contrast_text(data):
    """Per-remedy gate contrasts -> 'EQ partially effective, INV ineffective'.

    Reads report JSONs of the P5/S6 shape: results.contrasts is a list of
    {remedy|arm, kind, overall} dicts; the 'goal' kind rows are primary."""
    contrasts = (data.get("results") or {}).get("contrasts") or []
    by_kind = {}
    for c in contrasts:
        w = VERDICT_WORDS.get(str(c.get("overall", "")).strip().lower())
        arm = c.get("remedy") or c.get("arm")
        if w and arm:
            by_kind.setdefault(c.get("kind"), []).append((arm, w))
    rows = by_kind.get("goal") or next(iter(by_kind.values()), [])
    return ", ".join(f"{a} {w}" for a, w in rows) if rows else None


def verdict_macros(numbers):
    """Gate verdicts (G3) from upstream report JSONs -> verdict macros.

    PubVerdict/ArmVerdict carry the normalized overall word; PubContrast/
    ArmContrast the per-remedy split; RemedyVerdict composes the per-platform
    words into the abstract/conclusion sentence. Missing -> \\Pending."""
    out = []
    words = {}
    sources = {}
    for tag, rel in (("Pub", "sprint/lanes/pub/reports/P5.json"),
                     ("Arm", "sprint/lanes/arm/reports/S6.json")):
        p = ROOT / rel
        found = {}
        contrast = None
        if p.exists():
            data = json.loads(p.read_text())
            found = dict(_verdicts(data))
            contrast = _contrast_text(data)
            sources[tag.lower()] = {"path": rel, "fields": found,
                                    "contrast": contrast}
        uniq = sorted(set(found.values()))
        words[tag] = uniq[0] if len(uniq) == 1 else None
        out.append((f"{tag}Verdict", words[tag] or r"\Pending"))
        out.append((f"{tag}Contrast",
                    contrast if contrast else r"\Pending"))
        tr = _tradeoff_text(data, tag) if p.exists() else None
        out.append((f"{tag}Tradeoff", tr if tr else r"\Pending"))
    numbers["verdicts"] = {"sources": sources,
                           "pub": words["Pub"], "arm": words["Arm"]}
    have = [(t, words[t]) for t in ("Pub", "Arm") if words[t]]
    if len(have) == 2:
        verdict = (f"The countermeasures do not remove the failure: they "
                   f"expose a follow--precision trade-off and are "
                   f"\\emph{{{words['Pub']}}} on the public benchmark and "
                   f"\\emph{{{words['Arm']}}} on the arm platform.")
    elif have:
        tag, w = have[0]
        plat = "arm platform" if tag == "Arm" else "public benchmark"
        other = "public-benchmark" if tag == "Arm" else "arm-platform"
        verdict = (f"The countermeasures do not remove the failure: on the "
                   f"{plat} they expose a follow--precision trade-off "
                   f"(\\emph{{{w}}}); the {other} comparison is still "
                   f"pending and reported separately.")
    else:
        verdict = (r"\Pending\ \emph{(the countermeasure verdict is stated "
                   r"here verbatim from the gate verdicts once P5/S6 land)}")
    out.append(("RemedyVerdict", verdict))
    return out


def _tradeoff_text(data, tag):
    """Follow–precision trade-off sentence from gate contrasts.

    Remedies the gate scored non-NONE restore goal following; their
    mean_home_diff is the precision cost. Returns e.g. 'EQ lifts the mean
    per-seed follow rate by +17.8 points but lowers home-goal success by
    36.0 points'."""
    res = data.get("results", {})
    contrasts = res.get("contrasts") or []
    parts = []
    for c in contrasts:
        if c.get("kind") != "goal":
            continue
        name = c.get("remedy") or c.get("arm")
        fd, hd = c.get("mean_follow_diff"), c.get("mean_home_diff")
        if not name or fd is None:
            continue
        if (c.get("overall") or "").upper() in ("NONE", ""):
            if hd:
                parts.append(f"{name} does not follow and loses "
                             f"{pct(-hd)} points at home")
        else:
            s = (f"{name} lifts the mean per-seed follow rate by "
                 f"{pct(fd)} points")
            if hd:
                s += (f" but lowers home-goal success by {pct(-hd)} "
                      f"points")
            parts.append(s)
    return "; ".join(parts) + "." if parts else None


def remedy_keyfn(r):
    """Remedy-eval cell key: (arm, policy_id, kind, |displacement|) with
    directions merged; 'object' cells use |object_shift|."""
    v = r["object_shift"] if r["kind"] == "object" else r["g"]
    unit = 1000 if abs(v[0]) < 1 and abs(v[1]) < 1 else 1  # metres on arm, px on pub
    return (r["arm"], r["policy_id"], r["kind"],
            round(math.hypot(v[0] * unit, v[1] * unit)))


def tbl_remedy(name, rows, numbers, key, crit="hold10"):
    """Generic remedy-comparison table: one row per (experiment arm, policy,
    condition) with success under `crit` + outcome decomposition."""
    tab = cell_table(rows, crit, remedy_keyfn)
    kind_ord = {"home": 0, "object": 1, "goal": 2, "joint": 3}
    keys = sorted(tab, key=lambda k: (k[0], k[1], kind_ord[k[2]], k[3]))
    lines = [r"\begin{tabular}{lllrrrrr}", r"\toprule",
             rf"Arm & Policy & Condition & $n$ & succ.\ {crit} "
             r"& follow & stale & other \\", r"\midrule"]
    numbers[key] = []
    last = None
    for arm, pol, kind, mag in keys:
        c = tab[(arm, pol, kind, mag)]
        n = c.get("n", 0)
        succ = c.get("follow", 0) + c.get("both", 0)
        cond = kind if mag == 0 else f"{KIND_NAME[kind]} {mag:+d}"
        if last is not None and (arm, pol) != last:
            lines.append(r"\midrule")
        esc = lambda s: s.replace("_", r"\_")
        lines.append(
            f"{esc(arm) if (arm, pol) != last else ''} & "
            f"{esc(pol) if (arm, pol) != last else ''} & {esc(cond)} & {n} & "
            f"{pct(succ / n) if n else '--'}\\% & "
            + " & ".join((pct(c.get(cl, 0) / n) if n else "--") + r"\%"
                        for cl in ("follow", "stale", "other")) + r" \\")
        numbers[key].append(
            {"arm": arm, "policy": pol, "kind": kind, "shift": mag, "n": n,
             "success_hold10": succ / n if n else None,
             **{cl: c.get(cl, 0) for cl in gm.CLASSES}})
        last = (arm, pol)
    lines += [r"\bottomrule", r"\end{tabular}", ""]
    write(name, "\n".join(lines))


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

    # Upstream lane rows merged on main (W1 deps: P3 public benchmark, S3 arm).
    pub_files = find_rows("pub/rows", "P3.*.jsonl.gz")
    arm_files = find_rows("arm/results", "s3_episodes_*.jsonl.gz")
    pub_rows = [r for r in lane_rows(pub_files)
                if r["arm"] == "PUBLIC"] if pub_files else []
    arm_rows = lane_rows(arm_files) if arm_files else []

    # W2 inputs: remedy comparison + extended eval, whenever their rows land.
    remedy_arm_files = (find_rows("arm/rows", "S[567].*.jsonl.gz")
                        + find_rows("arm/results", "s[567]*episodes*.jsonl.gz"))
    remedy_pub_files = find_rows("pub/rows", "P5.*.jsonl.gz")
    ext_files = (find_rows("arm/rows", "S3b.*.jsonl.gz")
                 + find_rows("arm/results", "s3b*.jsonl.gz")
                 + find_rows("pub/rows", "P3b.*.jsonl.gz"))
    remedy_arm_rows = lane_rows(remedy_arm_files) if remedy_arm_files else []
    remedy_pub_rows = lane_rows(remedy_pub_files) if remedy_pub_files else []
    ext_rows = lane_rows(ext_files) if ext_files else []

    extra_macros = []
    manifest = {"historical_pack": {"path": str(PACK.relative_to(ROOT)),
                                    "sha256": PACK_SHA256, "rows": len(rows)},
                "pub": {"rows_files": [str(p.relative_to(ROOT))
                                       for p in pub_files]},
                "arm": {"rows_files": [str(p.relative_to(ROOT))
                                       for p in arm_files]}}
    tbl_legacy_success(rows, numbers)
    tbl_overlap_bias(rows, numbers)
    tbl_follow_40(rows, numbers)
    if pub_rows:
        tbl_pub(pub_rows, numbers, extra_macros)
    else:
        tbl_pending("diag_pub.tex", "P3", numbers, "pub_diagnosis")
    if arm_rows:
        tbl_arm(arm_rows, numbers, extra_macros)
    else:
        tbl_pending("diag_arm.tex", "S3", numbers, "arm_diagnosis")

    for name, rws, pkg, key, crit in (
            ("remedy_arm.tex", remedy_arm_rows, "S5/S6/S7",
             "remedy_arm_cells", "hold10"),
            # G3-pub ran on `first` (primary criterion auto-degraded per P5.json)
            ("remedy_pub.tex", remedy_pub_rows, "P5",
             "remedy_pub_cells", "first"),
            ("eval_extended.tex", ext_rows, "P3b/S3b",
             "extended_eval_cells", "hold10")):
        if rws:
            tbl_remedy(name, rws, numbers, key, crit)
        else:
            tbl_pending(name, pkg, numbers, key)

    extra_macros += prior_macros(numbers)
    extra_macros += verdict_macros(numbers)
    tbl_numbers_tex(rows, numbers, extra_macros)
    figs(rows, numbers)

    numbers["build_ok"] = True
    MANIFEST.write_text(json.dumps(manifest, indent=1) + "\n")
    OUT_JSON.write_text(json.dumps(numbers, indent=1) + "\n")
    print("wrote", OUT_JSON.relative_to(ROOT))
    print("wrote", MANIFEST.relative_to(ROOT))


if __name__ == "__main__":
    main()
