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

# Reader-facing display names. Internal arm/policy identifiers (CTRL, INV, EQ,
# *_S500, diffusion_pusht, ACT-ABS-HOME, ...) must never reach the PDF.
ARM_DISPLAY = {
    "CTRL": "fine-tune only",
    "INV": "image-shift",
    "EQ": "label-consistent shift",
    "CTRL_S500": "fine-tune only (500 steps)",
    "INV_S500": "image-shift (500 steps)",
    "EQ_S500": "label-consistent shift (500 steps)",
    "EQ14": "label-consistent shift (matched-range)",
    "INV14": "image-shift (matched-range)",
    "ACT-ABS-HOME": "ACT, absolute actions, home demos",
    "ACT-ABS-DIV": "ACT, absolute actions, varied-goal demos",
    "ACT-REL-HOME": "ACT, EE-relative actions, home demos",
    "ACT-REL-DIV": "ACT, EE-relative actions, varied-goal demos",
    "ACT_LEGACY": "ACT (legacy)",
    "DP_LEGACY": "Diffusion (legacy)",
    "PUBLIC": "public checkpoint",
    "DP-ABS-DIV": "Diffusion Policy, absolute actions, varied-goal demos",
    "DP-REL-HOME": "Diffusion Policy, EE-relative actions, home demos",
}
POLICY_DISPLAY = {"diffusion_pusht": "Diffusion Policy",
                  "vqbet_pusht": "VQ-BeT",
                  "ACT": "ACT", "DP": "Diffusion Policy",
                  "ACT_LEGACY": "ACT", "DP_LEGACY": "Diffusion"}


def disp_arm(a):
    return ARM_DISPLAY.get(a, a)


def disp_policy(p):
    return POLICY_DISPLAY.get(p, p)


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
    pol_name = {"vqbet_pusht": "VQ-BeT", "diffusion_pusht": "Diffusion Policy"}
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
    """Direction-aware cell key for arm rows: (policy, kind, gx_mm, gy_mm).
    For object shifts the goal does not move (g is zero); key those cells by
    the object displacement instead so they neither collapse into nor get
    labelled as the home cell."""
    v = r["g"]
    if r["kind"] == "object" and r.get("object_shift"):
        v = r["object_shift"]
    return (r["policy_id"], r["kind"],
            round(v[0] * 1000), round(v[1] * 1000))


def tbl_arm(rows, numbers, macros):
    """S3 arm-platform re-evaluation: three criteria plus the home-first share
    and the hold-10 outcome decomposition. Directions stay separate cells."""
    tabs = {c: cell_table(rows, c, arm_keyfn) for c in ("first", "hold10", "final")}
    pol_name = {"ACT_LEGACY": "ACT (legacy)", "DP_LEGACY": "Diffusion (legacy)"}
    order = {p: i for i, p in enumerate(("ACT_LEGACY", "DP_LEGACY"))}

    def cond_label(kind, gx, gy):
        if kind == "home":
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

    def cell(tab, pol, kind, gx, gy=0):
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

    # x/y asymmetry observation (S3b): the diffusion checkpoint partly follows
    # a +40 mm y shift under first-hit but not an x shift.
    def succ(tab, key):
        c = tab.get(key, {})
        return pct((c.get("follow", 0) + c.get("both", 0)) / c["n"]) if c.get("n") else None
    yp = ("DP_LEGACY", "goal", 0, 40)
    xp = ("DP_LEGACY", "goal", 40, 0)
    for key, crit, tag in ((yp, "first", "ArmDpGoalPYFortySuccFirst"),
                           (yp, "hold10", "ArmDpGoalPYFortySuccHold"),
                           (xp, "first", "ArmDpGoalPXFortySuccFirst")):
        v = succ(tabs[crit], key)
        if v is not None:
            macros.append((tag, v))
    nyp = tabs["hold10"].get(yp, {}).get("n", 0)
    if nyp:
        hf = sum(1 for r in rows
                 if arm_keyfn(r) == yp and r.get("valid", True)
                 and r.get("hit_home_first"))
        macros.append(("ArmDpGoalPYFortyHomeFirst", pct(hf / nyp)))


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
            if re.search(r"verdict|gate|g[23]", str(k), re.I):
                val = v if isinstance(v, str) else (
                    v.get("overall") if isinstance(v, dict) else None)
                if isinstance(val, str):
                    w = VERDICT_WORDS.get(val.strip().lower())
                    if w:
                        yield key, w
                        continue
            yield from _verdicts(v, key)
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from _verdicts(v, f"{prefix}[{i}]")


def _contrast_text(data):
    """Per-remedy gate contrasts -> 'label-consistent shift partially
    effective, image-shift ineffective' (display names only)."""
    contrasts = (data.get("results") or {}).get("contrasts") or []
    by_kind = {}
    for c in contrasts:
        w = VERDICT_WORDS.get(str(c.get("overall", "")).strip().lower())
        arm = c.get("remedy") or c.get("arm")
        if w and arm:
            by_kind.setdefault(c.get("kind"), []).append((disp_arm(arm), w))
    rows = by_kind.get("goal") or next(iter(by_kind.values()), [])
    if rows:
        return ", ".join(f"{a} {w}" for a, w in rows)
    kr = data.get("key_results") or {}
    g3 = kr.get("g3_goal_first") or {}
    w_eq = VERDICT_WORDS.get(str(g3.get("overall", "")).strip().lower())
    if w_eq and "inv14_follow_zero" in kr:
        parts = [("label-consistent shift", w_eq)]
        if kr.get("inv14_follow_zero"):
            parts.append(("image-shift", "ineffective"))
        return ", ".join(f"{a} {w}" for a, w in parts)
    return None


def verdict_macros(numbers):
    """Gate verdicts (G3) from upstream report JSONs -> verdict macros.

    PubVerdict/ArmVerdict carry the normalized overall word; PubContrast/
    ArmContrast the per-remedy split; RemedyVerdict composes the per-platform
    words into the abstract/conclusion sentence. Missing -> \\Pending."""
    out = []
    words = {}
    sources = {}
    for tag, rel in (("Pub", "sprint/lanes/pub/reports/P5.json"),
                     ("Arm", "sprint/lanes/arm/reports/S6.json"),
                     ("PubMatched", "sprint/lanes/pub/reports/P7.json")):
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
                           "pub": words["Pub"], "arm": words["Arm"],
                           "pub_matched": words.get("PubMatched")}
    have = [(t, words[t]) for t in ("Pub", "Arm") if words[t]]
    if len(have) == 2:
        verdict = (f"The countermeasures do not remove the failure: under "
                   f"the wide-range shift schedule they expose a "
                   f"follow--precision trade-off and are "
                   f"\\emph{{{words['Pub']}}} on the public benchmark and "
                   f"\\emph{{{words['Arm']}}} on the arm platform.")
    elif have:
        tag, w = have[0]
        plat = "arm platform" if tag == "Arm" else "public benchmark"
        scope = "" if tag == "Arm" else " under the wide-range shift schedule"
        other = "public-benchmark" if tag == "Arm" else "arm-platform"
        verdict = (f"The countermeasures do not remove the failure: on the "
                   f"{plat}{scope} they expose a follow--precision trade-off "
                   f"(\\emph{{{w}}}); the {other} comparison is still "
                   f"pending and reported separately.")
    else:
        verdict = (r"\Pending\ \emph{(the countermeasure verdict is stated "
                   r"here verbatim from the gate verdicts once P5/S6 land)}")
    if have and words.get("PubMatched"):
        verdict += (f" Under the matched-range schedule the replication "
                    f"is \\emph{{{words['PubMatched']}}}.")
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
        name = disp_arm(c.get("remedy") or c.get("arm") or "")
        fd, hd = c.get("mean_follow_diff"), c.get("mean_home_diff")
        if not name or fd is None:
            continue
        if (c.get("overall") or "").upper() in ("NONE", ""):
            if hd:
                parts.append(f"{name} does not follow and loses "
                             f"{pct(-hd)} percentage points on the home goal")
        else:
            s = (f"{name} lifts the mean per-seed follow rate by "
                 f"{pct(fd)} percentage points")
            if hd:
                s += (f" but lowers home-goal success by {pct(-hd)} "
                      f"percentage points")
            parts.append(s)
    if parts:
        return "; ".join(parts) + "."
    kr = data.get("key_results") or {}
    g3 = kr.get("g3_goal_first") or {}
    fd, hd = g3.get("mean_follow_diff"), g3.get("home_diff")
    if fd is None:
        return None
    s = (f"label-consistent shift lifts the mean per-seed follow rate by "
         f"{pct(fd)} percentage points")
    if hd is not None and abs(hd) < 0.02:
        s += " while home-goal success is preserved"
    elif hd:
        s += f" but lowers home-goal success by {pct(-hd)} percentage points"
    if kr.get("inv14_follow_zero"):
        s += "; image-shift neither follows the displaced goal nor harms " \
             "the home goal"
    return s + "."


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
        cond = kind if mag == 0 else f"{KIND_NAME[kind]} $\\pm${mag}"
        if last is not None and (arm, pol) != last:
            lines.append(r"\midrule")
        lines.append(
            f"{disp_arm(arm) if (arm, pol) != last else ''} & "
            f"{disp_policy(pol) if (arm, pol) != last else ''} & {cond} & {n} & "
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


# ---------------------------------------------------------------------------
# W2a: platform comparison, P5/P6/S5 report-driven tables and figures.
# ---------------------------------------------------------------------------

P5_SUMMARY = ROOT / "sprint/lanes/pub/reports/P5.summary.json"
P6_ANALYSIS = ROOT / "sprint/lanes/pub/reports/P6.analysis.json"
S5_REPORT = ROOT / "sprint/lanes/arm/reports/S5.json"
PUB_OVERLAP = PACK_DIR / "pub_overlap.json" if (PACK_DIR := Path(__file__).parent) else None
PUB_FIG_DIR = ROOT / "sprint/lanes/pub/reports"
P7_SUMMARY = ROOT / "sprint/lanes/pub/reports/P7.summary.json"
P3B_REPORT = ROOT / "sprint/lanes/pub/reports/P3b.json"
S6_SUMMARY = ROOT / "sprint/lanes/arm/reports/S6.summary.json"


def s6_macros(numbers):
    """S6 arm-remedy prose macros: per-seed mean/range of key cells."""
    if not S6_SUMMARY.exists():
        return []
    cells = json.loads(S6_SUMMARY.read_text()).get("cells", [])

    def vals(arm, kind, shift, field):
        return [c[field] / c["n"] for c in cells
                if c.get("arm") == arm and c.get("kind") == kind
                and abs((c.get("shift") or 0.0) - shift) < 1e-9
                and c.get(field) is not None and c.get("n")]

    def succ(arm, kind, shift, crit):
        f, b = vals(arm, kind, shift, f"follow_{crit}"), \
               vals(arm, kind, shift, f"both_{crit}")
        return [a + bb for a, bb in zip(f, b)] if f and len(f) == len(b) \
            else []

    out = []

    def emit(name, v):
        if v:
            m = sum(v) / len(v)
            out.append((name + "Mean", pct(m)))
            out.append((name + "Rng", f"{pct(min(v))}--{pct(max(v))}"))

    emit("ArmHomeHomeHold", succ("ACT-ABS-HOME", "home", 0.0, "hold10"))
    emit("ArmDivHomeHold", succ("ACT-ABS-DIV", "home", 0.0, "hold10"))
    # The S6 EE-relative numbers measured an evaluation artifact and are
    # superseded by S6b (see s6b_macros); do not emit macros from them here.
    emit("ArmHomeGoalFortyFollow",
         vals("ACT-ABS-HOME", "goal", 0.04, "follow_hold10"))
    emit("ArmDivGoalFortyFollow",
         vals("ACT-ABS-DIV", "goal", 0.04, "follow_hold10"))
    emit("ArmHomeGoalFortyStale",
         vals("ACT-ABS-HOME", "goal", 0.04, "stale_hold10"))
    emit("ArmDivGoalFortyStale",
         vals("ACT-ABS-DIV", "goal", 0.04, "stale_hold10"))
    emit("ArmHomeGoalTwentyStale",
         vals("ACT-ABS-HOME", "goal", 0.02, "stale_hold10"))
    emit("ArmDivObjForty", succ("ACT-ABS-DIV", "object", 0.04, "hold10"))
    emit("ArmHomeObjForty", succ("ACT-ABS-HOME", "object", 0.04, "hold10"))
    hv, dv = succ("ACT-ABS-HOME", "home", 0.0, "hold10"), \
             succ("ACT-ABS-DIV", "home", 0.0, "hold10")
    if hv and dv:
        out.append(("ArmDivHomeDrop",
                    pct(sum(hv) / len(hv) - sum(dv) / len(dv))))
    hf, df = vals("ACT-ABS-HOME", "goal", 0.04, "follow_hold10"), \
             vals("ACT-ABS-DIV", "goal", 0.04, "follow_hold10")
    if hf and df:
        out.append(("ArmDivFollowGain",
                    pct(sum(df) / len(df) - sum(hf) / len(hf))))
    return out


def p3b_macros(numbers):
    """P3b extended-evaluation prose macros from the report's key_results."""
    if not P3B_REPORT.exists():
        return []
    kr = json.loads(P3B_REPORT.read_text()).get("key_results", {})
    obj = kr.get("object_first_by_shift", {})
    gl = kr.get("goal_first_by_shift", {})
    jt = kr.get("joint_first_by_shift", {})
    gn = {g["shift"]: g["tracking_gain"]
          for g in kr.get("diffusion_goal_gain", [])}
    out = []
    if obj:
        vals = sorted(obj.values())
        out.append(("PubObjFirstRng",
                    f"{pct(vals[0])}--{pct(vals[-1])}"))
    for name, src, shift in (
            ("PubGoalFirstTwelve", gl, "12.0"),
            ("PubGoalFirstTwentyFour", gl, "24.0"),
            ("PubJointFirstTwelve", jt, "12.0")):
        if shift in src:
            out.append((name, pct(src[shift])))
    for name, shift in (("PubGoalGainTwelve", 12.0),
                        ("PubGoalGainTwentyFour", 24.0),
                        ("PubGoalGainFortyEight", 48.0)):
        if shift in gn:
            out.append((name, f"{gn[shift]:.2f}"))
    return out


def mean_rng(vals, nd=2):
    """'mean [min--max]' LaTeX fragment over a per-seed value list."""
    vals = [v for v in vals if v is not None]
    if not vals:
        return "--"
    m = sum(vals) / len(vals)
    return f"{m:.{nd}f} [{min(vals):.{nd}f}, {max(vals):.{nd}f}]"


def tbl_platforms(numbers, macros):
    """Two-platform comparison: observations, actions, success criterion,
    episode length, displacement units/magnitudes, and whether the success
    regions of home and displaced goals can overlap (computed geometrically)."""
    pub_ov = {}
    if PUB_OVERLAP.exists():
        pub_ov = json.loads(PUB_OVERLAP.read_text())
    lines = [r"\begin{tabular}{p{30mm}p{52mm}p{52mm}}", r"\toprule",
             r" & Arm platform & Public benchmark \\", r"\midrule",
             r"Observation & two $224{\times}224$ RGB views + 5 joint angles"
             r" & one $96{\times}96$ RGB view + agent position \\",
             r"Action & absolute planar end-effector position, 10\,Hz"
             r" & end-effector position targets, 16-step window \\",
             r"Success criterion & within 15\,mm and $5^\circ$ of the goal"
             r" & block--goal coverage $\geq 0.95$ (orientation-aware) \\",
             r"Episode length & 600 steps, non-terminating & 300 steps \\",
             r"Displacement & mm; goal/joint/object, $10$--$40$"
             r" & px; goal/object/joint $12,24,48,72$ \\",
             r"Home--displaced overlap & possible: "
             + f"{pct(overlap_share(10))}\\% at 10\\,mm, "
             + f"{pct(overlap_share(20))}\\% at 20\\,mm, 0\\% at 40\\,mm"
             r" & impossible at every tested amplitude (max "
             + f"{(pub_ov.get('amplitudes', {}).get('12') or {}).get('max_min_coverage', 0):.3f}"
             r" coverage at 12\,px) \\",
             r"\bottomrule", r"\end{tabular}", ""]
    write("platforms.tex", "\n".join(lines))
    numbers["platform_overlap"] = {
        "arm_pct": {m: overlap_share(m) for m in (10, 20, 40)},
        "pub": pub_ov}
    best = (pub_ov.get("amplitudes", {}).get("12") or {}).get("max_min_coverage")
    if best is not None:
        macros.append(("PubOverlapMaxCoverage", f"{best:.3f}"))


def tbl_pub_main(numbers, macros):
    """W2a main table for the public-benchmark remedies.

    remedy_pub_home.tex: per experiment arm, mean [range] over 3 training
    seeds of home success under the three criteria, tracking gain, and the
    pooled median endpoint-to-new-goal distance (P6).
    remedy_pub_classes.tex: 4-class outcome split for goal and joint cells,
    under first-hit and hold-10 (mean over seeds)."""
    if not P5_SUMMARY.exists():
        tbl_pending("remedy_pub_home.tex", "P5", numbers, "pub_home_cells")
        tbl_pending("remedy_pub_classes.tex", "P5", numbers, "pub_class_cells")
        return
    cells = json.loads(P5_SUMMARY.read_text())["cells"]
    gains = json.loads(P5_SUMMARY.read_text())["gains"]
    p6 = json.loads(P6_ANALYSIS.read_text()) if P6_ANALYSIS.exists() else {}
    p6a = p6.get("part_a", {})

    arms = [a for a in ("CTRL", "INV", "EQ") if any(c["arm"] == a for c in cells)]
    s500 = [a for a in ("CTRL_S500", "INV_S500", "EQ_S500")
            if any(c["arm"] == a for c in cells)]

    def cell(arm, kind, shift, seed):
        for c in cells:
            if (c["arm"], c["kind"], c["shift"], c["train_seed"]) == \
                    (arm, kind, shift, seed):
                return c
        return {}

    def seeds(arm):
        return sorted({c["train_seed"] for c in cells if c["arm"] == arm})

    # --- table 1: home criteria + gain + endpoint median ------------------
    lines = [r"\begin{tabular}{lrrrrr}", r"\toprule",
             r"Arm & succ.\ first & succ.\ hold-10 & succ.\ final "
             r"& tracking gain & median end$\to$goal (px) \\", r"\midrule"]
    numbers["pub_home_cells"] = []
    for group in (arms, s500):
        if not group:
            continue
        if group is s500:
            lines.append(r"\midrule")
        for arm in group:
            ss = seeds(arm)
            rates = {crit: [cell(arm, "home", 0.0, s).get("success_" + crit)
                            for s in ss] for crit in gm.CRITERIA}
            n_home = cell(arm, "home", 0.0, ss[0]).get("n", 0)
            rates = {k: [v / n_home for v in vs if v is not None]
                     for k, vs in rates.items()}
            gn = [g["tracking_gain"] for g in gains
                  if g["arm"] == arm and g["kind"] == "goal"]
            med = (p6a.get(arm) or {}).get(
                "d_end_to_displaced_goal", {}).get("p50")
            med_s = f"{med:.1f}" if med is not None else "--"
            lines.append(
                f"{disp_arm(arm)} & {mean_rng(rates['first'])} & "
                f"{mean_rng(rates['hold10'])} & {mean_rng(rates['final'])} & "
                f"{mean_rng(gn)} & {med_s} \\\\")
            numbers["pub_home_cells"].append(
                {"arm": arm, "seeds": ss, "n_home": n_home,
                 **{f"home_{c}": rates[c] for c in gm.CRITERIA},
                 "tracking_gain": gn, "endpoint_p50": med})
    lines += [r"\bottomrule", r"\end{tabular}", ""]
    write("remedy_pub_home.tex", "\n".join(lines))

    # --- table 2: 4-class split on goal/joint under first and hold10 ------
    lines = [r"\begin{tabular}{llrrrrrrrr}", r"\toprule",
             r" & & \multicolumn{4}{c}{first-hit} "
             r"& \multicolumn{4}{c}{hold-10} \\",
             r"\cmidrule(lr){3-6}\cmidrule(lr){7-10}",
             r"Arm & shift & follow & both & stale & other "
             r"& follow & both & stale & other \\", r"\midrule"]
    numbers["pub_class_cells"] = []
    for group in (arms, s500):
        if not group:
            continue
        if group is s500:
            lines.append(r"\midrule")
        for arm in group:
            ss = seeds(arm)
            first_kind = True
            for kind, shift in (("goal", 72.0), ("joint", 72.0)):
                vals = {crit: {cl: [] for cl in gm.CLASSES}
                        for crit in ("first", "hold10")}
                n_tot = 0
                for s in ss:
                    c = cell(arm, kind, shift, s)
                    n = c.get("n", 0) or 1
                    n_tot = c.get("n", 0)
                    for crit in vals:
                        for cl in gm.CLASSES:
                            vals[crit][cl].append(c.get(cl + "_" + crit, 0) / n)
                row = [mean_rng(vals[crit][cl])
                       for crit in ("first", "hold10") for cl in gm.CLASSES]
                lines.append(
                    f"{disp_arm(arm) if first_kind else ''} & {kind} & "
                    + " & ".join(row) + r" \\")
                numbers["pub_class_cells"].append(
                    {"arm": arm, "kind": kind, "shift": shift,
                     "n": n_tot, **{f"{cl}_{cr}": vals[cr][cl]
                                    for cr in vals for cl in gm.CLASSES}})
                first_kind = False
    lines += [r"\bottomrule", r"\end{tabular}", ""]
    write("remedy_pub_classes.tex", "\n".join(lines))

    # --- prose macros for the bounded conclusion --------------------------
    def arm_gain_rng(arm):
        g = [g["tracking_gain"] for g in gains
             if g["arm"] == arm and g["kind"] == "goal"]
        return (min(g), max(g)) if g else (None, None)

    lo, hi = arm_gain_rng("EQ")
    if lo is not None:
        macros.append(("PubEqGainRange", f"{lo:.2f}--{hi:.2f}"))
    lo, hi = arm_gain_rng("CTRL")
    if lo is not None:
        macros.append(("PubCtrlGainRange", f"{lo:.2f}--{hi:.2f}"))
    for arm, tag in (("EQ", "Eq"), ("CTRL", "Ctrl")):
        med = (p6a.get(arm) or {}).get(
            "d_end_to_displaced_goal", {}).get("p50")
        if med is not None:
            macros.append((f"Pub{tag}EndpointMedian", f"{med:.1f}"))
    eq_first = [cell("EQ", "goal", 72.0, s).get("success_first", 0)
                / (cell("EQ", "goal", 72.0, s).get("n", 1) or 1)
                for s in seeds("EQ")]
    if eq_first:
        macros.append(("PubEqFollowFirstRange",
                       f"{pct(min(eq_first))}--{pct(max(eq_first))}"))
    eq_home = [cell("EQ", "home", 0.0, s).get("success_first", 0)
               / (cell("EQ", "home", 0.0, s).get("n", 1) or 1)
               for s in seeds("EQ")]
    ctrl_home = [cell("CTRL", "home", 0.0, s).get("success_first", 0)
                 / (cell("CTRL", "home", 0.0, s).get("n", 1) or 1)
                 for s in seeds("CTRL")]
    if eq_home and ctrl_home:
        macros.append(("PubEqHomeDrop",
                       pct(sum(ctrl_home) / len(ctrl_home)
                           - sum(eq_home) / len(eq_home))))
    inv_home = [cell("INV", "home", 0.0, s).get("success_first", 0)
                / (cell("INV", "home", 0.0, s).get("n", 1) or 1)
                for s in seeds("INV")]
    if inv_home and ctrl_home:
        macros.append(("PubInvHomeDrop",
                       pct(sum(ctrl_home) / len(ctrl_home)
                           - sum(inv_home) / len(inv_home))))
    eq_hold = [cell("EQ", "goal", 72.0, s).get("success_hold10", 0)
               / (cell("EQ", "goal", 72.0, s).get("n", 1) or 1)
               for s in seeds("EQ")]
    if eq_hold:
        macros.append(("PubEqFollowHoldRange",
                       f"{pct(min(eq_hold))}--{pct(max(eq_hold))}"))
    p6c = p6.get("part_c", {}).get("EQ", {})
    if p6c.get("n_first_hit"):
        macros.append(("PubEqFirstHitN",
                       f"{p6c['n_first_hit']}/2400"))
        macros.append(("PubEqHoldShare",
                       pct(p6c.get("p_hold10"))))

    # Label-consistency check (P4 eq_check) + protocol constants.
    eqc = ROOT / "sprint/lanes/pub/reports/P4.eq_check.json"
    if eqc.exists():
        eq = json.loads(eqc.read_text())
        macros.append(("PubEqCheckDiff",
                       f"{eq.get('render_mean_abs_diff', 0):.4f}"))
        macros.append(("PubEqCheckSym",
                       f"{eq.get('eq_symmetry_max_abs_px', 0):.1f}"))
    macros += [("PubTrainSteps", "20{,}000"), ("PubEvalInits", "100"),
               ("PubEvalDirs", "4"), ("PubShiftPx", "72"),
               ("PubTrainSeeds", "3"), ("PubSampling", "DDPM-100"),
               ("PubWideShiftImgPx", "72"), ("PubWideShiftEnv", "384"),
               ("PubMatchedShiftImgPx", "14"),
               ("PubMatchedShiftEnv", "74.7"),
               ("PubWideRatio", f"{384 / 72:.1f}"),
               ("PubMatchedRatio", f"{74.7 / 72:.2f}")]

    # `stale` IS geometrically possible on the public benchmark (only `both`
    # is ruled out): fine-tuned arms produce it at nonzero first-hit rates
    # (pooled over seeds per arm x condition).
    pooled = {}
    for c in cells:
        if c["kind"] in ("goal", "joint") and c.get("n"):
            k = (c["arm"], c["kind"])
            pooled.setdefault(k, [0, 0])
            pooled[k][0] += c.get("stale_first", 0)
            pooled[k][1] += c["n"]
    nz = [s / n for s, n in pooled.values() if s]
    if nz:
        macros.append(("PubStaleFtRange",
                       f"{pct(min(nz))}--{pct(max(nz))}"))


def tbl_pub_matched(numbers, macros):
    """P7 matched-range replication beside the P5 wide-range arms.

    remedy_pub_matched.tex: one side-by-side table --- matched-range rows
    (CTRL re-evaluated under the P7 protocol, EQ14, INV14) after the
    wide-range rows (CTRL, INV, EQ) from P5. Columns: undisplaced-goal
    success under the three criteria, tracking gain under goal shifts, and
    displaced-goal success under first-hit and hold-10; every cell is the
    per-seed mean [range]. Pending while P7.summary.json is absent."""
    if not P7_SUMMARY.exists():
        tbl_pending("remedy_pub_matched.tex", "P7", numbers,
                    "pub_matched_cells")
        return
    p7 = json.loads(P7_SUMMARY.read_text())
    p5 = json.loads(P5_SUMMARY.read_text()) if P5_SUMMARY.exists() else {}
    groups = (("matched", p7.get("cells", []), p7.get("gains", []),
               ("CTRL", "INV14", "EQ14")),
              ("wide", p5.get("cells", []), p5.get("gains", []),
               ("CTRL", "INV", "EQ")))

    def cell(cells, arm, kind, shift, seed):
        for c in cells:
            if (c.get("arm"), c.get("kind"), c.get("shift"),
                    c.get("train_seed")) == (arm, kind, shift, seed):
                return c
        return {}

    lines = [r"\begin{tabular}{llrrrrrr}", r"\toprule",
             r"Schedule & arm & home first & home hold-10 & home final "
             r"& gain & goal first & goal hold-10 \\", r"\midrule"]
    numbers["pub_matched_cells"] = []
    base = {"EQ14": "label-consistent shift",
            "INV14": "image-shift"}
    cap = {}
    for sched, cells, gains, arm_order in groups:
        arms = [a for a in arm_order if any(c["arm"] == a for c in cells)]
        if not arms:
            continue
        if sched == "wide":
            lines.append(r"\midrule")
        for arm in arms:
            ss = sorted({c["train_seed"] for c in cells if c["arm"] == arm})

            def rate(kind, shift, crit):
                out = []
                for s in ss:
                    c = cell(cells, arm, kind, shift, s)
                    n = c.get("n") or 1
                    if c.get(crit) is not None:
                        out.append(c[crit] / n)
                return out

            gn = [g["tracking_gain"] for g in gains
                  if g.get("arm") == arm and g.get("kind") == "goal"]
            name = base.get(arm, disp_arm(arm))
            vals = {"hf": rate('home', 0.0, 'success_first'),
                    "hh": rate('home', 0.0, 'success_hold10'),
                    "gn": gn,
                    "gf": rate('goal', 72.0, 'success_first'),
                    "gh": rate('goal', 72.0, 'success_hold10')}
            cap[(sched, arm)] = vals
            lines.append(
                f"{sched} & {name} & {mean_rng(rate('home', 0.0, 'success_first'))} & "
                f"{mean_rng(rate('home', 0.0, 'success_hold10'))} & "
                f"{mean_rng(rate('home', 0.0, 'success_final'))} & "
                f"{mean_rng(gn)} & "
                f"{mean_rng(rate('goal', 72.0, 'success_first'))} & "
                f"{mean_rng(rate('goal', 72.0, 'success_hold10'))} \\\\")
            numbers["pub_matched_cells"].append(
                {"schedule": sched, "arm": arm, "seeds": ss})
    lines += [r"\bottomrule", r"\end{tabular}", ""]
    write("remedy_pub_matched.tex", "\n".join(lines))

    def mv(arm, what):
        v = [x for x in cap.get(("matched", arm), {}).get(what, [])
             if x is not None]
        return (sum(v) / len(v), min(v), max(v)) if v else None

    def emit(name, arm, what, nd=1):
        r = mv(arm, what)
        if r:
            macros.append((name + "Mean", f"{100 * r[0]:.{nd}f}"))
            macros.append((name + "Rng",
                           f"{100 * r[1]:.{nd}f}--{100 * r[2]:.{nd}f}"))

    emit("PubEqMGoalFirst", "EQ14", "gf")
    emit("PubEqMGoalHold", "EQ14", "gh")
    emit("PubEqMHomeFirst", "EQ14", "hf")
    emit("PubEqMHomeHold", "EQ14", "hh")
    emit("PubCtrlMHomeFirst", "CTRL", "hf")
    emit("PubCtrlMHomeHold", "CTRL", "hh")
    emit("PubInvMHomeHold", "INV14", "hh")
    r = mv("EQ14", "gn")
    if r:
        macros.append(("PubEqMGainMean", f"{r[0]:.2f}"))
    r = mv("INV14", "gn")
    if r:
        macros.append(("PubInvMGainMean", f"{r[0]:.2f}"))


def tbl_baseline_arm(numbers, macros):
    """S5 arm-platform baseline: pilot learning curve and 3-seed final eval."""
    if not S5_REPORT.exists():
        tbl_pending("baseline_arm.tex", "S5", numbers, "baseline_arm")
        return
    s5 = json.loads(S5_REPORT.read_text())
    pc, fe = s5["pilot_curve"], s5["final_eval"]
    lines = [r"\begin{tabular}{lrr}", r"\toprule",
             r"Training seed & $n$ & succ.\ first-hit \\", r"\midrule"]
    # Table 1 must agree with the prose, which quotes the paired S6 evaluation
    # of the same checkpoints; the S5 final eval was an earlier separate run
    # (run-to-run variance of a few points). Prefer S6 summary cells.
    per_seed = {}
    n_eval = 50
    if S6_SUMMARY.exists():
        for c in json.loads(S6_SUMMARY.read_text()).get("cells", []):
            if c["arm"] == "ACT-ABS-HOME" and c["kind"] == "home":
                per_seed[str(c["train_seed"])] = \
                    (c.get("follow_first", 0) + c.get("both_first", 0)) / c["n"]
                n_eval = c["n"]
    if not per_seed:
        per_seed = fe.get("per_seed_first_hit", {})
        n_eval = int(str(fe.get("eval_seeds", "0")).split("-")[-1]) + 1 \
            - int(str(fe.get("eval_seeds", "0-0")).split("-")[0])
    rates = []
    for seed in sorted(per_seed):
        rates.append(per_seed[seed])
        lines.append(f"{seed} & {n_eval} & {pct(per_seed[seed])}\\% \\\\")
    mean_rate = sum(rates) / len(rates) if rates else 0.0
    g2 = fe.get("gate_g2", {})
    lines += [r"\midrule",
              f"mean & & {pct(mean_rate)}\\% \\\\",
              r"\bottomrule", r"\end{tabular}", ""]
    write("baseline_arm.tex", "\n".join(lines))
    numbers["baseline_arm"] = {"per_seed_first_hit": per_seed,
                               "source": "S6.summary.json home cells (paired evaluation)",
                               "gate_g2": g2, "pilot_curve": pc}
    macros.append(("ArmBaselineMean", pct(mean_rate)))
    macros.append(("ArmBaselineMin", pct(min(rates) if rates else 0.0)))
    for upd, tag in ((5000, "FiveK"), (40000, "FortyK")):
        if upd in pc["checkpoint_updates"]:
            i = pc["checkpoint_updates"].index(upd)
            for crit, tag2 in (("success_first", "First"),
                               ("success_hold10", "Hold"),
                               ("success_final", "Final")):
                macros.append((f"ArmCurve{tag2}{tag}",
                               pct(pc[crit][i])))


def fig_endpoint_cdf(numbers):
    """Vector ECDF of endpoint distance to the displaced goal.

    Regenerates the P6 raster figure from committed P3/P5 rows:
    dist(block_pose_end[:2], goal_pose[:2]) over displaced (goal+joint)
    valid rollouts, one curve per arm, reader-facing names."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    series = {}
    for files in (find_rows("pub/rows", "P3.diffusion_pusht.*.jsonl.gz"),
                  find_rows("pub/rows", "P5.*.jsonl.gz")):
        for r in lane_rows(files):
            if r["kind"] not in ("goal", "joint") or not r.get("valid", True):
                continue
            name = ("off-the-shelf Diffusion Policy"
                    if r["arm"] == "PUBLIC" else disp_arm(r["arm"]))
            series.setdefault(name, []).append(
                math.dist(r["block_pose_end"][:2], r["goal_pose"][:2]))
    if not series:
        return
    fig, ax = plt.subplots(figsize=(4.2, 3.0))
    for name, ds in series.items():
        ds.sort()
        ax.plot(ds, [(i + 1) / len(ds) for i in range(len(ds))],
                lw=1.2, label=name)
    ax.set_xlabel("endpoint distance to displaced goal (sim px)")
    ax.set_ylabel("CDF")
    ax.set_xlim(0, 250)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=6, loc="best")
    fig.tight_layout()
    fig.savefig(FIGS / "fig_endpoint_cdf.pdf")
    fig.savefig(FIGS / "fig_endpoint_cdf.png", dpi=150)
    plt.close(fig)
    numbers["fig_endpoint_cdf"] = {k: len(v) for k, v in series.items()}


def fig_eq_hold(numbers):
    """Two-panel vector figure for label-consistent first-hit rollouts.

    Rebuilds the P6 raster: (a) histogram of stored final coverage vs the
    displaced goal for rollouts that reached it under first-hit, (b) signed
    overshoot along the displacement direction."""
    files = find_rows("pub/rows", "P5.*.jsonl.gz")
    rows = [r for r in lane_rows(files)
            if r["arm"] == "EQ" and r["kind"] in ("goal", "joint")
            and r.get("hit_current_first")]
    if not rows:
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cov = [r["final_coverage_current"] for r in rows]
    over = []
    for r in rows:
        n = math.hypot(*r["g"])
        if n:
            over.append(sum((r["block_pose_end"][i] - r["goal_pose"][i])
                            * r["g"][i] for i in range(2)) / n)
    fig, axes = plt.subplots(1, 2, figsize=(6.2, 2.6))
    axes[0].hist(cov, bins=30, color="C2")
    axes[0].axvline(0.95, color="k", lw=0.8, ls="--")
    axes[0].set_xlabel("final coverage vs displaced goal")
    axes[0].set_title(f"label-consistent first hits (n={len(cov)})",
                      fontsize=8)
    axes[1].hist(over, bins=40, color="C2")
    axes[1].axvline(0, color="k", lw=0.8)
    axes[1].set_xlabel("signed overshoot along $g$ (sim px)")
    axes[1].set_title("block end relative to displaced goal", fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGS / "fig_eq_hold.pdf")
    fig.savefig(FIGS / "fig_eq_hold.png", dpi=150)
    plt.close(fig)
    numbers["fig_eq_hold"] = {"n_first_hit": len(rows)}


def fig_pub_home_gain(numbers):
    """Scatter: per-seed home first-hit success vs tracking gain (P5)."""
    if not P5_SUMMARY.exists():
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cells = json.loads(P5_SUMMARY.read_text())["cells"]
    gains = json.loads(P5_SUMMARY.read_text())["gains"]
    fig, ax = plt.subplots(figsize=(4.2, 3.0))
    marker = {"CTRL": "o", "INV": "s", "EQ": "^",
              "CTRL_S500": "o", "INV_S500": "s", "EQ_S500": "^"}
    colours = {"CTRL": "C0", "INV": "C1", "EQ": "C2",
               "CTRL_S500": "C0", "INV_S500": "C1", "EQ_S500": "C2"}
    plotted = set()
    for g in gains:
        if g["kind"] != "goal":
            continue
        arm, s = g["arm"], g["train_seed"]
        home = next((c for c in cells
                     if c["arm"] == arm and c["kind"] == "home"
                     and c["train_seed"] == s), None)
        if not home or not home.get("n"):
            continue
        label = disp_arm(arm)
        kw = {} if arm.endswith("_S500") else {}
        ax.scatter(home["success_first"] / home["n"], g["tracking_gain"],
                   marker=marker.get(arm, "o"), c=colours.get(arm, "C7"),
                   alpha=0.45 if arm.endswith("_S500") else 0.95,
                   label=label if label not in plotted else None, **kw)
        plotted.add(label)
    ax.set_xlabel("home success (first-hit)")
    ax.set_ylabel("tracking gain")
    ax.axhline(0, color="0.6", lw=0.5)
    ax.legend(fontsize=6, loc="best")
    fig.tight_layout()
    fig.savefig(FIGS / "fig_home_gain_scatter.pdf")
    fig.savefig(FIGS / "fig_home_gain_scatter.png", dpi=150)
    plt.close(fig)
    numbers["fig_home_gain_scatter"] = True


def fig_criteria_sensitivity(pub_rows, arm_rows, numbers):
    """Same rollouts scored under all three criteria, one panel per platform:
    the controlled arm baseline (ACT, absolute actions, home demonstrations)
    and the public-benchmark fine-tune-only control (matched-range package),
    pooled over training seeds."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    panels = []

    def panel(rows, conds):
        labels, vals = [], []
        for kind, mag, name in conds:
            sel = [r for r in rows if r["kind"] == kind and r.get("valid", True)
                   and abs(remedy_keyfn(r)[3] - mag) < 1e-9]
            if not sel:
                continue
            labels.append(name)
            vals.append([sum(bool(r[f"hit_current_{c}"]) for r in sel) / len(sel)
                         for c in gm.CRITERIA])
        return labels, vals

    pub = [r for r in _pub_rows("P7.diffusion_pusht.CTRL.*.jsonl.gz")]
    if pub:
        panels.append(("public benchmark (fine-tune only)",
                       *panel(pub, (("home", 0, "home"),
                                    ("goal", 72, "goal 72 px"),
                                    ("joint", 72, "joint 72 px")))))
    arm = [r for r in arm_rows if r["arm"] == "ACT-ABS-HOME"]
    if arm:
        panels.append(("arm platform (ACT, home demos)",
                       *panel(arm, (("home", 0, "home"),
                                    ("goal", 20, "goal 20 mm"),
                                    ("goal", 40, "goal 40 mm"),
                                    ("object", 40, "object 40 mm")))))
    if not panels:
        return
    fig, axes = plt.subplots(1, len(panels), figsize=(3.6 * len(panels), 2.6),
                             sharey=True)
    if len(panels) == 1:
        axes = [axes]
    for ax, (title, labels, vals) in zip(axes, panels):
        x = range(len(labels))
        w = 0.27
        for i, crit in enumerate(gm.CRITERIA):
            ax.bar([xx + i * w for xx in x], [v[i] for v in vals],
                   width=w, label={"first": "first-hit", "hold10": "hold-10",
                                   "final": "final"}[crit])
        ax.set_xticks([xx + w for xx in x])
        ax.set_xticklabels(labels, fontsize=7)
        ax.set_title(title, fontsize=8)
        ax.set_ylim(0, 1)
    axes[0].set_ylabel("success rate")
    axes[-1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIGS / "fig_criteria.pdf")
    fig.savefig(FIGS / "fig_criteria.png", dpi=150)
    plt.close(fig)
    numbers["fig_criteria"] = {t: dict(zip(l, v)) for t, l, v in panels}


def ots_stale_macros(numbers):
    """Stale rate of the off-the-shelf public checkpoints over every displaced
    cell (diagnosis scan + extended evaluation), per criterion."""
    rows = [r for r in _pub_rows("P3.*.jsonl.gz") + _pub_rows("P3b.*.jsonl.gz")
            if r["arm"] == "PUBLIC" and r["kind"] in ("goal", "joint")]
    if not rows:
        return []
    out, rec = [], {}
    for crit, tag in (("first", "First"), ("hold10", "Hold")):
        tab = cell_table(rows, crit, remedy_keyfn)
        worst = max(((c.get("stale", 0) / c["n"], k) for k, c in tab.items()
                     if c.get("n")), default=(0, None))
        rec[crit] = {"max_rate": worst[0], "cell": list(worst[1]) if worst[1] else None}
        out.append((f"PubOtsStaleMax{tag}", pct(worst[0])))
        z = [k for k, c in tab.items() if k[3] == 72]
        out.append((f"PubOtsStaleSeventyTwo{tag}",
                    pct(sum(tab[k].get("stale", 0) for k in z)
                        / max(1, sum(tab[k]["n"] for k in z)))))
    numbers["pub_offtheshelf_stale"] = rec
    return out


def fig_s5_curve(numbers):
    """S5 pilot learning curve: success vs updates under the three criteria."""
    if not S5_REPORT.exists():
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    pc = json.loads(S5_REPORT.read_text())["pilot_curve"]
    fig, ax = plt.subplots(figsize=(4.0, 2.8))
    for crit in gm.CRITERIA:
        ax.plot([u / 1000 for u in pc["checkpoint_updates"]],
                pc["success_" + crit], marker="o", label=crit)
    ax.set_xlabel("training updates (k)")
    ax.set_ylabel("success rate")
    ax.set_ylim(0, 1)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIGS / "fig_s5_curve.pdf")
    fig.savefig(FIGS / "fig_s5_curve.png", dpi=150)
    plt.close(fig)
    numbers["fig_s5_curve"] = pc


# ---------------------------------------------------------------------------
# W2: controlled arm diagnosis, Diffusion varied-goal arm, hardware agreement,
# amplitude sweep and the post-hoc coverage-threshold sensitivity analysis.
# ---------------------------------------------------------------------------

P8_SUMMARY = ROOT / "sprint/lanes/pub/reports/P8.summary.json"
S7_SUMMARY = ROOT / "sprint/lanes/arm/reports/S7.summary.json"
THRESHOLDS = (0.80, 0.85, 0.90, 0.95)
NUM_WORDS = {12: "Twelve", 24: "TwentyFour", 48: "FortyEight", 72: "SeventyTwo"}


def _per_seed(cells, arm, kind, shift, field, denom_field="n"):
    """{train_seed: field/n} for one (arm, kind, shift) cell family."""
    out = {}
    for c in cells:
        if (c.get("arm") == arm and c.get("kind") == kind
                and abs((c.get("shift") or 0.0) - shift) < 1e-9
                and c.get(denom_field)):
            k, n = out.get(c["train_seed"], (0, 0))
            out[c["train_seed"]] = (k + c[field], n + c[denom_field])
    return {s: k / n for s, (k, n) in out.items() if n}


def _emit_rng(out, name, d, scale=100.0, nd=1):
    """Append <name>Mean and <name>Rng macros over per-seed values."""
    v = list(d.values()) if isinstance(d, dict) else list(d)
    if not v:
        return
    m = sum(v) / len(v)
    out.append((name + "Mean", f"{scale * m:.{nd}f}"))
    out.append((name + "Rng", f"{scale * min(v):.{nd}f}--{scale * max(v):.{nd}f}"))


def s6_controlled_macros(numbers):
    """Controlled arm baseline (home demos) as the primary arm diagnosis, plus
    success-based contrasts for the varied-goal arm (gate metric is follow)."""
    if not S6_SUMMARY.exists():
        return []
    cells = json.loads(S6_SUMMARY.read_text())["cells"]
    out = []
    for arm, tag in (("ACT-ABS-HOME", "Home"), ("ACT-ABS-DIV", "Div")):
        for kind, shift, ctag in (("goal", 0.04, "GoalForty"),
                                  ("goal", 0.02, "GoalTwenty"),
                                  ("joint", 0.04, "JointForty"),
                                  ("object", 0.04, "ObjForty")):
            _emit_rng(out, f"Arm{tag}{ctag}Succ",
                      _per_seed(cells, arm, kind, shift, "success_hold10"))
        _emit_rng(out, f"Arm{tag}HomeFirst",
                  _per_seed(cells, arm, "home", 0.0, "success_first"))
    _emit_rng(out, "ArmHomeJointFortyStale",
              _per_seed(cells, "ACT-ABS-HOME", "joint", 0.04, "stale_hold10"))
    fc = _per_seed(cells, "ACT-ABS-HOME", "goal", 0.04, "follow_hold10")
    fr = _per_seed(cells, "ACT-ABS-DIV", "goal", 0.04, "follow_hold10")
    diffs = [fr[s] - fc[s] for s in sorted(set(fc) & set(fr))]
    if diffs:
        out.append(("ArmDivFollowGainRng",
                    f"{100 * min(diffs):.1f}--{100 * max(diffs):.1f}"))
    numbers["arm_controlled_diagnosis"] = {
        k: v for k, v in out}
    return out


def s7_macros(numbers):
    """Diffusion Policy trained on varied-goal demonstrations. No matched
    home-demonstration Diffusion control exists, so only its own levels are
    emitted; no contrast against the ACT baseline is computed."""
    if not S7_SUMMARY.exists():
        return []
    cells = json.loads(S7_SUMMARY.read_text())["cells"]
    out = []
    _emit_rng(out, "DpDivHomeHold",
              _per_seed(cells, "DP-ABS-DIV", "home", 0.0, "success_hold10"))
    _emit_rng(out, "DpDivGoalFortySucc",
              _per_seed(cells, "DP-ABS-DIV", "goal", 0.04, "success_hold10"))
    _emit_rng(out, "DpDivJointFortySucc",
              _per_seed(cells, "DP-ABS-DIV", "joint", 0.04, "success_hold10"))
    _emit_rng(out, "DpRelHomeHold",
              _per_seed(cells, "DP-REL-HOME", "home", 0.0, "success_hold10"))
    numbers["dp_varied_goal"] = {k: v for k, v in out}
    return out


def _pub_rows(pattern):
    return [r for r in lane_rows(find_rows("pub/rows", pattern))
            if r.get("valid", True)]


def hw_agreement_macros(numbers):
    """Same fine-tune-only models and initial states, evaluated on the two
    evaluation hardware set-ups (wide-range package vs matched-range package):
    per-rollout agreement of the first-hit outcome."""
    a = {(r["train_seed"], r["kind"], tuple(r["g"]), r["reset_seed"]): r
         for r in lane_rows(find_rows("pub/rows", "P5.diffusion_pusht.CTRL.s*.jsonl.gz"))}
    b = {(r["train_seed"], r["kind"], tuple(r["g"]), r["reset_seed"]): r
         for r in lane_rows(find_rows("pub/rows", "P7.diffusion_pusht.CTRL.s*.jsonl.gz"))}
    common = sorted(set(a) & set(b))
    if not common:
        return []
    out = []
    res = {}
    for crit in gm.CRITERIA:
        f = f"hit_current_{crit}"
        k = sum(a[x][f] == b[x][f] for x in common)
        res[crit] = k
    n = len(common)
    out.append(("HwAgreeFirst", f"{res['first']:,}".replace(",", "{,}")
                + "/" + f"{n:,}".replace(",", "{,}")))
    out.append(("HwAgreeFirstPct", pct(res["first"] / n)))
    out.append(("HwAgreeHoldPct", pct(res["hold10"] / n)))
    # The displaced cells are all failures for the control on both set-ups and agree trivially,
    # so per-rollout reproducibility is read from the home cell alone.
    home = [x for x in common if x[1] == "home"]
    home_extra = {}
    if home:
        f = "hit_current_first"
        kh = sum(a[x][f] == b[x][f] for x in home)
        ra = sum(bool(a[x][f]) for x in home) / len(home)
        rb = sum(bool(b[x][f]) for x in home) / len(home)
        out.append(("HwAgreeHomeFirst", f"{kh}/{len(home)}"))
        out.append(("HwAgreeHomeFirstPct", pct(kh / len(home))))
        out.append(("HwHomeFirstDiff", f"{abs(100 * (ra - rb)):.1f}"))
        home_extra = {"home_n": len(home), "home_agree_first": kh, "home_first_rate": [ra, rb]}
    numbers["hardware_agreement"] = {"n": n, **{f"agree_{c}": res[c] for c in res}, **home_extra}
    return out


def pub_final_macros(numbers):
    """Fine-tune-only control at home under each criterion (matched-range
    package): the final-frame criterion is near zero even for the control."""
    if not P7_SUMMARY.exists():
        return []
    cells = json.loads(P7_SUMMARY.read_text())["cells"]
    out = []
    for crit, tag in (("first", "First"), ("hold10", "Hold"), ("final", "Final")):
        _emit_rng(out, f"PubCtrlHome{tag}",
                  _per_seed(cells, "CTRL", "home", 0.0, f"success_{crit}"))
        _emit_rng(out, f"PubEqMHome{tag}X",
                  _per_seed(cells, "EQ14", "home", 0.0, f"success_{crit}"))
    numbers["pub_home_criteria_control"] = {k: v for k, v in out}
    return out


def _amp_cells():
    """Goal-only cells for CTRL and EQ14 at 12/24/48 px (sweep) and 72 px
    (matched-range package), plus their tracking gains."""
    cells, gains = [], []
    for p in (P8_SUMMARY, P7_SUMMARY):
        if p.exists():
            d = json.loads(p.read_text())
            src = "sweep" if p == P8_SUMMARY else "matched"
            for c in d["cells"]:
                if c["kind"] == "goal" and (src == "matched" or c["shift"] < 72):
                    cells.append(c)
            for g in d.get("gains", []):
                if g["kind"] == "goal" and (src == "matched" or g["shift"] < 72):
                    gains.append(g)
    return cells, gains



VERDICT_WORD = {"EFFECTIVE": "effective", "PARTIAL": "partially effective",
                "NONE": "not effective", "MISSING": "missing"}


def pub_gate_macros(numbers):
    """Fixed-rule gate (goalmetrics.gate_g3) at the maximum goal-only shift,
    under both first-hit and hold-10, for both shift ranges."""
    out, rec = [], {}
    for path, sched, arms in ((P5_SUMMARY, "Wide", (("EQ", "Eq"), ("INV", "Inv"))),
                              (P7_SUMMARY, "Matched", (("EQ14", "Eq"), ("INV14", "Inv")))):
        if not path.exists():
            continue
        summ = json.loads(path.read_text())
        for arm, tag in arms:
            for crit, ctag in (("first", "First"), ("hold10", "Hold")):
                g = gm.gate_g3(summ, "gym_pusht", "diffusion_pusht", "CTRL",
                               arm, 72.0, crit, "goal")
                rec[f"{sched}|{arm}|{crit}"] = g
                pre = f"Gate{sched}{tag}{ctag}"
                out.append((pre + "Verdict", VERDICT_WORD[g["overall"]]))
                if g["overall"] != "MISSING":
                    out.append((pre + "Follow", f"{100 * g['mean_follow_diff']:+.1f}"))
                    out.append((pre + "Home", f"{100 * g['mean_home_diff']:+.1f}"))
                    out.append((pre + "FollowAbs", f"{abs(100 * g['mean_follow_diff']):.1f}"))
                    out.append((pre + "HomeAbs", f"{abs(100 * g['mean_home_diff']):.1f}"))
                    d = g["per_seed_follow_diff"]
                    out.append((pre + "FollowRng",
                                f"{100 * min(d):+.1f} to {100 * max(d):+.1f}"))
    # Joint shift (the re-fixturing scenario of the introduction) at 72 px,
    # matched range: same fixed rule, reported alongside the goal-only gate.
    if P7_SUMMARY.exists():
        summ = json.loads(P7_SUMMARY.read_text())
        try:
            g = gm.gate_g3(summ, "gym_pusht", "diffusion_pusht", "CTRL",
                           "EQ14", 72.0, "first", "joint")
            rec["Matched|EQ14|first|joint"] = g
            if g["overall"] != "MISSING":
                out.append(("GateMatchedEqJointFirstVerdict",
                            VERDICT_WORD[g["overall"]]))
                out.append(("GateMatchedEqJointFirstFollow",
                            f"{100 * g['mean_follow_diff']:+.1f}"))
                out.append(("GateMatchedEqJointFirstFollowAbs",
                            f"{abs(100 * g['mean_follow_diff']):.1f}"))
                out.append(("GateMatchedEqJointFirstHome",
                            f"{100 * g['mean_home_diff']:+.1f}"))
                d = g["per_seed_follow_diff"]
                out.append(("GateMatchedEqJointFirstFollowRng",
                            f"{100 * min(d):+.1f} to {100 * max(d):+.1f}"))
        except Exception:
            pass
    numbers["pub_gates_both_criteria"] = rec
    return out


S6B_SUMMARY = ROOT / "sprint/lanes/arm/reports/S6b.summary.json"


def s6b_macros(numbers):
    """S6b corrected EE-relative re-evaluation: the fixed rule vs the S6
    control, recomputed through goalmetrics.gate_g3 on the merged summaries."""
    if not (S6B_SUMMARY.exists() and S6_SUMMARY.exists()):
        return []
    rel = json.loads(S6B_SUMMARY.read_text()).get("cells", [])
    ctrl = [c for c in json.loads(S6_SUMMARY.read_text()).get("cells", [])
            if c.get("arm") == "ACT-ABS-HOME"]
    if not rel or not ctrl:
        return []
    merged = {"cells": ctrl + rel}
    platform, policy = ctrl[0]["platform"], ctrl[0]["policy_id"]
    out, rec = [], {}
    for crit, ctag in (("first", "First"), ("hold10", "Hold")):
        g = gm.gate_g3(merged, platform, policy, "ACT-ABS-HOME",
                       "ACT-REL-HOME", 0.04, crit, "goal")
        rec[crit] = g
        if g.get("overall") == "MISSING":
            continue
        pre = f"ArmRelFixGate{ctag}"
        out.append((pre + "Verdict", VERDICT_WORD[g["overall"]]))
        out.append((pre + "Follow", f"{100 * g['mean_follow_diff']:+.1f}"))
        out.append((pre + "Home", f"{100 * g['mean_home_diff']:+.1f}"))
        d = g["per_seed_follow_diff"]
        out.append((pre + "FollowRng",
                    f"{100 * min(d):+.1f} to {100 * max(d):+.1f}"))
    home = [c["success_first"] / c["n"] for c in rel
            if c.get("kind") == "home" and c.get("n")]
    if home:
        out.append(("ArmRelFixHomeFirstMean", pct(sum(home) / len(home))))
        out.append(("ArmRelFixHomeFirstRng",
                    f"{pct(min(home))}--{pct(max(home))}"))
    # Roundtrip decoding bias of the defective wrapper, from the report's
    # roundtrip-consistency table (the row naming the legacy decode path).
    md = ROOT / "sprint/lanes/arm/reports/S6b.md"
    if md.exists():
        import re as _re
        for line in md.read_text().splitlines():
            if line.startswith("| legacy"):
                vals = _re.findall(r"\|\s*([0-9]+\.[0-9]+)\s*", line)
                if len(vals) >= 3:
                    out.append(("ArmRelDecodeBiasMean", f"{float(vals[0]):.1f}"))
                    out.append(("ArmRelDecodeBiasMax", f"{float(vals[2]):.1f}"))
                break
    numbers["s6b_rel_gate"] = rec
    return out


S7B_SUMMARY = ROOT / "sprint/lanes/arm/reports/S7b.summary.json"


def s7b_macros(numbers):
    """S7b controlled diffusion-policy comparison (DP varied-goal vs the
    matched home-goal control, same host, 25 paired initial states)."""
    if not S7B_SUMMARY.exists():
        return []
    summ = json.loads(S7B_SUMMARY.read_text())
    cells = summ.get("cells", [])
    if not cells:
        return []
    out, rec = [], {}
    for crit, ctag in (("first", "First"), ("hold10", "Hold")):
        g = gm.gate_g3(summ, "so100_mujoco", "DP", "DP-ABS-HOME",
                       "DP-ABS-DIV", 0.04, crit, "goal")
        rec[crit] = g
        if g.get("overall") == "MISSING":
            continue
        pre = f"DpDivGate{ctag}"
        out.append((pre + "Verdict", VERDICT_WORD[g["overall"]]))
        out.append((pre + "Follow", f"{100 * g['mean_follow_diff']:+.1f}"))
        out.append((pre + "Home", f"{100 * g['mean_home_diff']:+.1f}"))
        out.append((pre + "HomeAbs", f"{abs(100 * g['mean_home_diff']):.1f}"))
        d = g["per_seed_follow_diff"]
        out.append((pre + "FollowRng",
                    f"{100 * min(d):+.1f} to {100 * max(d):+.1f}"))

    def cellvals(arm, kind, shift, field):
        return [c[field] / c["n"] for c in cells
                if c.get("arm") == arm and c.get("kind") == kind
                and abs((c.get("shift") or 0.0) - shift) < 1e-9 and c.get("n")]

    def emit(name, v):
        if v:
            out.append((name + "Mean", pct(sum(v) / len(v))))
            out.append((name + "Rng", f"{pct(min(v))}--{pct(max(v))}"))

    emit("DpHomeGoalFortyStale", cellvals("DP-ABS-HOME", "goal", 0.04,
                                          "stale_hold10"))
    emit("DpHomeGoalFortySucc", cellvals("DP-ABS-HOME", "goal", 0.04,
                                         "success_hold10"))
    emit("DpCtrlHomeFirst", cellvals("DP-ABS-HOME", "home", 0.0,
                                     "success_first"))
    numbers["s7b_dp_gate"] = rec
    return out


S4_DATASETS = ROOT / "sprint/lanes/arm/reports/S4.datasets.json"
S7C_REPORT_MD = ROOT / "sprint/lanes/arm/reports/S7c.md"
S7C_SUMMARY = ROOT / "sprint/lanes/arm/reports/S7c.summary.json"
S7B_REPORT_MD = ROOT / "sprint/lanes/arm/reports/S7b.md"


def _md_num(tok):
    tok = tok.strip().replace("**", "")
    try:
        return float(tok)
    except ValueError:
        return None


def s7c_macros(numbers):
    """S7c corrected-wrapper re-evaluation of the EE-relative diffusion arm
    (DP-REL-HOME): fix validation, displaced-cell hit_current under hold-10
    vs the S7b absolute-action control, and hit_home rates. Per-cell values
    are parsed from the arm lane report tables (computed with goalmetrics)."""
    if not S7C_REPORT_MD.exists():
        return []
    lines = S7C_REPORT_MD.read_text().splitlines()
    out = []
    for ln in lines:
        cells = [c.strip() for c in ln.split("|")]
        if len(cells) == 5 and cells[1] == "home":
            bad, fix = _md_num(cells[2]), _md_num(cells[3])
            if bad is not None and fix is not None:
                out.append(("DpRelBrokenHomeFirst", f"{100*bad:.1f}"))
                out.append(("DpRelFixHomeFirst", f"{100*fix:.1f}"))
    rows = []
    for ln in lines:
        cells = [c.strip() for c in ln.split("|")]
        if len(cells) == 7 and cells[1] and cells[1] != "cell" and not cells[1].startswith("-"):
            vals = [_md_num(c) for c in cells[2:6]]
            if all(v is not None for v in vals):
                rows.append((cells[1], vals))
    disp = [(c, v) for c, v in rows if c != "home"]
    if disp:
        out.append(("DpRelDisplacedHoldMin", f"{100*min(v[1] for _, v in disp):.0f}"))
        out.append(("DpRelDisplacedHoldMax", f"{100*max(v[1] for _, v in disp):.0f}"))
        out.append(("DpRelHomeHoldMin", f"{100*min(v[3] for _, v in disp):.0f}"))
        out.append(("DpRelHomeHoldMax", f"{100*max(v[3] for _, v in disp):.0f}"))
    for c, v in rows:
        if c == "home":
            out.append(("DpRelFixHomeHold", f"{100*v[1]:.1f}"))
    if S7B_REPORT_MD.exists():
        abs_max = None
        for ln in S7B_REPORT_MD.read_text().splitlines():
            cells = [c.strip() for c in ln.split("|")]
            if (len(cells) == 9 and cells[1] and cells[1] not in ("cell", "home")
                    and not cells[1].startswith("-")):
                v = _md_num(cells[6])
                if v is not None:
                    abs_max = v if abs_max is None else max(abs_max, v)
        if abs_max is not None:
            out.append(("DpAbsDisplacedHoldMax", f"{100*abs_max:.0f}"))
    return out


def s4_demo_macros(numbers):
    """Expert-demonstration acceptance rates (RT1 S5): quality-gate yield of
    the home vs varied-goal demonstration sets, from the S4 manifest."""
    if not S4_DATASETS.exists():
        return []
    ds = json.loads(S4_DATASETS.read_text()).get("datasets", {})
    out = []
    for key, tag in (("home", "Home"), ("div", "Div")):
        d = ds.get(key)
        if not d:
            continue
        lo, hi = d.get("seed_range", [0, 0])
        slots = hi - lo + 1
        q = d.get("qualified", 0)
        if slots and q:
            out.append((f"Demo{tag}Accept", pct(q / slots)))
            out.append((f"Demo{tag}Slots", str(slots)))
    return out


def _eq14_first_at(amp, fallback):
    """Per-seed mean first-hit rate of the matched-range arm at one goal-only amplitude."""
    per = {}
    for r in _pub_rows("P9.diffusion_pusht.EQ14.s*.jsonl.gz"):
        if r["kind"] == "goal" and round(math.hypot(*r["g"][:2])) == amp:
            k = per.setdefault(r["train_seed"], [0, 0])
            k[0] += bool(r["hit_current_first"]); k[1] += 1
    rates = [k / n for k, n in per.values() if n] or list(fallback)
    return f"{100 * sum(rates) / len(rates):.1f}"


def p9_macros(numbers):
    """Subpixel hypothesis test (P9): pre-registered prediction failed, with
    directional support; 32 px is the peak of the extended amplitude scan."""
    p = ROOT / "sprint/lanes/pub/reports/P9.json"
    if not p.exists():
        return []
    kr = json.loads(p.read_text())["key_results"]
    deltas = sorted(kr["per_seed_delta_pp"].values())
    vals32 = sorted(kr["eq14_32px_first"].values())
    out = [("PubSubpixDeltaMin", f"{deltas[0]:.1f}"),
           ("PubSubpixDeltaMax", f"{deltas[-1]:.1f}"),
           ("PubEqAmpThirtyTwoFirstMean", _eq14_first_at(32, vals32)),
           ("PubSubpixPrediction",
            "did not hold" if not kr["prediction_holds"] else "held")]
    numbers["p9_subpixel"] = kr
    return out


def fig_amplitude(numbers):
    """Goal-only success (first-hit, hold-10) and tracking gain vs amplitude."""
    cells, gains = _amp_cells()
    if not cells:
        return []
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    amps = (12, 24, 48, 72)
    out, rec = [], {}
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.5))
    for arm, col, mk in (("CTRL", "C0", "o"), ("EQ14", "C2", "^")):
        for ax, field in ((axes[0], "success_first"), (axes[1], "success_hold10")):
            m, lo, hi = [], [], []
            for a in amps:
                v = list(_per_seed(cells, arm, "goal", float(a), field).values())
                m.append(sum(v) / len(v)); lo.append(min(v)); hi.append(max(v))
                rec[(arm, field, a)] = v
            ax.plot(amps, m, marker=mk, color=col, label=disp_arm(arm))
            ax.fill_between(amps, lo, hi, color=col, alpha=0.2, lw=0)
        gm_, glo, ghi = [], [], []
        for a in amps:
            v = [g["tracking_gain"] for g in gains
                 if g["arm"] == arm and abs(g["shift"] - a) < 1e-9]
            gm_.append(sum(v) / len(v)); glo.append(min(v)); ghi.append(max(v))
            rec[(arm, "gain", a)] = v
        axes[2].plot(amps, gm_, marker=mk, color=col, label=disp_arm(arm))
        axes[2].fill_between(amps, glo, ghi, color=col, alpha=0.2, lw=0)
    for ax, t in zip(axes, ("success, first-hit", "success, hold-10",
                            "tracking gain")):
        ax.set_xticks(amps)
        ax.set_xlabel("goal displacement (env px)")
        ax.set_title(t, fontsize=8)
        ax.grid(alpha=0.3)
    axes[0].set_ylim(0, 0.7); axes[1].set_ylim(0, 0.7)
    axes[2].axhline(1, color="0.5", lw=0.6, ls="--")
    axes[2].axhline(0, color="0.5", lw=0.6)
    axes[0].legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(FIGS / "fig_amplitude.pdf")
    fig.savefig(FIGS / "fig_amplitude.png", dpi=150)
    plt.close(fig)
    for arm, tag in (("CTRL", "Ctrl"), ("EQ14", "EqM")):
        for a in amps:
            _emit_rng(out, f"Pub{tag}Amp{NUM_WORDS[a]}First",
                      rec[(arm, "success_first", a)])
            _emit_rng(out, f"Pub{tag}Amp{NUM_WORDS[a]}Hold",
                      rec[(arm, "success_hold10", a)])
        allg = [g for a in amps for g in rec[(arm, "gain", a)]]
        out.append((f"Pub{tag}AmpGainRng", f"{min(allg):.2f}--{max(allg):.2f}"))
    numbers["amplitude_sweep"] = {f"{k[0]}|{k[1]}|{k[2]}": v for k, v in rec.items()}
    return out


def threshold_sensitivity(numbers):
    """POST-HOC analysis (not pre-registered): first-hit success when the
    coverage threshold is lowered from 0.95, using the per-rollout maximum
    coverage of the placed goal (`max_coverage_current`). Only the
    matched-range package and the amplitude sweep log this field."""
    p7 = _pub_rows("P7.*.jsonl.gz")
    p8 = _pub_rows("P8.*.jsonl.gz")
    rows = [r for r in p7 + p8 if "max_coverage_current" in r]
    if not rows:
        return []
    conds = [("home", 0, p7), ("goal", 12, p8), ("goal", 24, p8),
             ("goal", 48, p8), ("goal", 72, p7)]
    arms = ("CTRL", "INV14", "EQ14")
    fine = [round(0.80 + 0.005 * i, 3) for i in range(31)]
    res = {}
    for arm in arms:
        for kind, amp, src in conds:
            sel = [r for r in src if r["arm"] == arm and r["kind"] == kind
                   and round(math.hypot(*r["g"])) == amp]
            if not sel:
                continue
            seeds = sorted({r["train_seed"] for r in sel})
            curve = []
            for t in fine:
                per = []
                for s in seeds:
                    rs = [r for r in sel if r["train_seed"] == s]
                    per.append(sum(r["max_coverage_current"] >= t - 1e-12
                                   for r in rs) / len(rs))
                curve.append(per)
            res[(arm, kind, amp)] = {"seeds": seeds, "n_per_seed":
                                     len(sel) // len(seeds), "curve": curve}
    # consistency with the logged first-hit flag at the registered threshold
    mism = sum((r["max_coverage_current"] >= 0.95) != bool(r["hit_current_first"])
               for r in rows)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, len(conds), figsize=(7.4, 2.3), sharey=True)
    colours = {"CTRL": "C0", "INV14": "C1", "EQ14": "C2"}
    for ax, (kind, amp, _) in zip(axes, conds):
        for arm in arms:
            d = res.get((arm, kind, amp))
            if not d:
                continue
            m = [sum(p) / len(p) for p in d["curve"]]
            ax.plot(fine, m, color=colours[arm], lw=1.2,
                    label=disp_arm(arm).replace(" (matched-range)", ""))
            ax.fill_between(fine, [min(p) for p in d["curve"]],
                            [max(p) for p in d["curve"]],
                            color=colours[arm], alpha=0.2, lw=0)
        ax.axvline(0.95, color="k", lw=0.6, ls="--")
        ov = None
        if PUB_OVERLAP.exists() and kind == "goal":
            ov = (json.loads(PUB_OVERLAP.read_text()).get("amplitudes", {})
                  .get(str(amp)) or {}).get("max_min_coverage")
        if ov and ov > fine[0]:
            ax.axvspan(fine[0], ov, color="0.85", lw=0, zorder=0)
        ax.set_title("home" if kind == "home" else f"goal {amp}\\,px".replace("\\,", " "),
                     fontsize=8)
        ax.set_xlabel("coverage threshold", fontsize=7)
        ax.tick_params(labelsize=6)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("success (first-hit)")
    axes[0].set_ylim(0, 1)
    axes[0].legend(fontsize=5, loc="lower left", framealpha=0.9)
    fig.tight_layout()
    fig.savefig(FIGS / "fig_threshold.pdf")
    fig.savefig(FIGS / "fig_threshold.png", dpi=150)
    plt.close(fig)
    # table at the four reporting thresholds
    idx = {t: fine.index(round(t, 3)) for t in THRESHOLDS}
    lines = [r"\begin{tabular}{ll" + "r" * len(THRESHOLDS) + "}", r"\toprule",
             r"Arm & condition & " + " & ".join(f"{t:.2f}" for t in THRESHOLDS)
             + r" \\", r"\midrule"]
    last = None
    out = []
    for arm in arms:
        for kind, amp, _ in conds:
            d = res.get((arm, kind, amp))
            if not d:
                continue
            vals = [d["curve"][idx[t]] for t in THRESHOLDS]
            cond = "home" if kind == "home" else f"goal {amp}\\,px"
            name = (disp_arm(arm) if arm != "CTRL" else "fine-tune only") \
                if arm != last else ""
            if last is not None and arm != last:
                lines.append(r"\midrule")
            lines.append(f"{name} & {cond} & " + " & ".join(
                f"{pct(sum(v) / len(v))}" for v in vals) + r" \\")
            last = arm
            tag = {"CTRL": "Ctrl", "INV14": "InvM", "EQ14": "EqM"}[arm]
            ctag = "Home" if kind == "home" else NUM_WORDS[amp]
            for t, v in zip(THRESHOLDS, vals):
                ttag = {0.80: "Eighty", 0.85: "EightyFive",
                        0.90: "Ninety", 0.95: "NinetyFive"}[t]
                out.append((f"Thr{tag}{ctag}{ttag}", pct(sum(v) / len(v))))
    lines += [r"\bottomrule", r"\end{tabular}", ""]
    write("threshold_sensitivity.tex", "\n".join(lines))
    small = [sum(v) / len(v) for (arm, kind, amp), d in res.items()
             if arm == "EQ14" and kind == "goal" and amp in (12, 24, 48)
             for v in [d["curve"][idx[0.90]]]]
    if small:
        out.append(("ThrEqMSmallNinetyMin", pct(min(small))))
        out.append(("ThrEqMSmallNinetyMax", pct(max(small))))
    out.append(("ThrRows", f"{len(rows):,}".replace(",", "{,}")))
    out.append(("ThrMismatch", str(mism)))
    numbers["threshold_sensitivity"] = {
        "post_hoc": True, "thresholds": fine, "rows": len(rows),
        "mismatch_at_095": mism,
        "cells": {f"{k[0]}|{k[1]}|{k[2]}": v for k, v in res.items()}}
    return out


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
    # S3b supersedes the original S3 small-sample re-evaluation once accepted:
    # same schema, paired initial states over the full condition grid. Its rows
    # name the policies ACT/DP with the legacy arm in the `arm` field, so the
    # policy id is normalised to the ACT_LEGACY/DP_LEGACY form the tables expect.
    pub_files = find_rows("pub/rows", "P3.*.jsonl.gz")
    s3b_files = find_rows("arm/rows", "S3b.*.jsonl.gz")
    arm_files = find_rows("arm/results", "s3_episodes_*.jsonl.gz")
    pub_rows = [r for r in lane_rows(pub_files)
                if r["arm"] == "PUBLIC"] if pub_files else []
    if s3b_files:
        arm_rows = []
        for r in lane_rows(s3b_files):
            r = dict(r)
            r["policy_id"] = {"ACT": "ACT_LEGACY", "DP": "DP_LEGACY"}.get(
                r["policy_id"], r["policy_id"])
            arm_rows.append(r)
        arm_files = s3b_files
    else:
        arm_rows = lane_rows(arm_files) if arm_files else []

    # W2 inputs: remedy comparison + extended eval, whenever their rows land.
    # Controlled arm comparison: the three ACT arms of one package only (the
    # Diffusion varied-goal arm has no matched control and is reported in prose).
    remedy_arm_files = find_rows("arm/rows", "S6.*.jsonl.gz")
    remedy_pub_files = find_rows("pub/rows", "P5.*.jsonl.gz")
    ext_files = find_rows("pub/rows", "P3b.*.jsonl.gz")
    remedy_arm_rows = lane_rows(remedy_arm_files) if remedy_arm_files else []
    # S6b supersedes the S6 EE-relative rows: the original evaluation decoded
    # relative actions with mismatched normalisation statistics, so those
    # numbers measured an evaluation artifact (see reports/S6b.md).
    s6b_files = find_rows("arm/rows", "S6b.*.jsonl.gz")
    if s6b_files:
        remedy_arm_rows = [r for r in remedy_arm_rows
                           if r.get("arm") != "ACT-REL-HOME"]
        remedy_arm_rows += lane_rows(s6b_files)
    remedy_pub_rows = lane_rows(remedy_pub_files) if remedy_pub_files else []
    ext_rows = lane_rows(ext_files) if ext_files else []

    extra_macros = []
    report_inputs = [str(p.relative_to(ROOT)) for p in (
        P5_SUMMARY, P6_ANALYSIS, S5_REPORT, P7_SUMMARY, P3B_REPORT,
        S6_SUMMARY, P8_SUMMARY, S7_SUMMARY, S6B_SUMMARY, S7B_SUMMARY,
        S4_DATASETS, S7C_SUMMARY, S7C_REPORT_MD, S7B_REPORT_MD,
        ROOT / "sprint/lanes/arm/reports/S6b.md",
        ROOT / "sprint/lanes/pub/reports/P9.json",
        ROOT / "sprint/lanes/evid/reports/E3.json",
        ROOT / "sprint/lanes/pub/reports/P4.eq_check.json",
        ROOT / "sprint/lanes/pub/reports/P5.json",
        ROOT / "sprint/lanes/arm/reports/S6.json",
        ROOT / "sprint/lanes/pub/reports/P7.json")
        if p.exists()]
    manifest = {"historical_pack": {"path": str(PACK.relative_to(ROOT)),
                                    "sha256": PACK_SHA256, "rows": len(rows)},
                "pub": {"rows_files": [str(p.relative_to(ROOT))
                                       for p in pub_files]},
                "arm": {"rows_files": [str(p.relative_to(ROOT))
                                       for p in arm_files]},
                "report_inputs": sorted(report_inputs)}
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

    # W2a additions.
    tbl_platforms(numbers, extra_macros)
    tbl_pub_main(numbers, extra_macros)
    tbl_pub_matched(numbers, extra_macros)
    tbl_baseline_arm(numbers, extra_macros)
    fig_endpoint_cdf(numbers)
    fig_eq_hold(numbers)
    fig_pub_home_gain(numbers)
    fig_criteria_sensitivity(pub_rows, remedy_arm_rows, numbers)
    fig_s5_curve(numbers)

    extra_macros += prior_macros(numbers)
    extra_macros += p3b_macros(numbers)
    extra_macros += s6_macros(numbers)
    extra_macros += verdict_macros(numbers)
    extra_macros += s6_controlled_macros(numbers)
    extra_macros += s7_macros(numbers)
    extra_macros += hw_agreement_macros(numbers)
    extra_macros += pub_final_macros(numbers)
    extra_macros += pub_gate_macros(numbers)
    extra_macros += s6b_macros(numbers)
    extra_macros += s7b_macros(numbers)
    extra_macros += s7c_macros(numbers)
    extra_macros += s4_demo_macros(numbers)
    extra_macros += p9_macros(numbers)
    extra_macros += fig_amplitude(numbers)
    extra_macros += threshold_sensitivity(numbers)
    extra_macros += ots_stale_macros(numbers)
    tbl_numbers_tex(rows, numbers, extra_macros)
    figs(rows, numbers)

    numbers["build_ok"] = True
    MANIFEST.write_text(json.dumps(manifest, indent=1) + "\n")
    OUT_JSON.write_text(json.dumps(numbers, indent=1) + "\n")
    print("wrote", OUT_JSON.relative_to(ROOT))
    print("wrote", MANIFEST.relative_to(ROOT))


if __name__ == "__main__":
    main()
