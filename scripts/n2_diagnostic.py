"""N2 — bounded selected-versus-final checkpoint diagnostic.

Implements item N2 of reports/final_review_20260917/FINAL_REVIEW_AND_NEXT_PLAN.md:
for each of the nine trained students, compare the checkpoint chosen by the
selection rule (lowest validation L1) against that model's own final step_005000
checkpoint, on five goal locations with fresh development seeds, A0 only.

Design constraints enforced here, per the plan:
  * A new run directory. The completed campaign is read-only for this diagnostic;
    no file inside runs/student_campaign_20260910_095428_89133ce2 is ever written.
  * A0 only, fixed in advance; no mode search.
  * Fresh seeds in a band that collides with no previously used evaluation band.
  * A global stop cap; the root STOP marker is still honoured per episode.
  * Every model difference is preserved: the nine selected checkpoints are the
    ones the campaign actually registered, and the old results are untouched.

Parallelism: N independent worker processes share nothing. Nodes (one per model x
checkpoint-role) are handed out through an exclusive claim board using the
project's existing atomic-write primitive, with stale-claim reclamation by pid +
creation time. Episodes are seeded per job and hold no cross-job state, so a
parallel run is bit-identical to a serial one; only execution order differs.

Measured on this machine (2026-09-17), act_a0, five locations:
  * 1 worker: 6.4 s/episode -> 1800 episodes ~ 3.2 h, GPU ~16%, ~1.8 GiB RSS.
  * 2 workers: ~3.9 s/episode combined -> ~2.0 h, GPU ~46%, ~3.6 GiB RSS total.
The speedup is ~1.6x, not 2x: workers contend for the GPU. Two workers is the
ceiling here because free RAM is the binding constraint, not GPU or CPU.

This is a diagnostic protocol, not a continuation of the completed campaign.

Usage:
  python scripts/n2_diagnostic.py --preflight            # checks only, runs nothing
  python scripts/n2_diagnostic.py --status               # progress from a paused/finished run
  python scripts/n2_diagnostic.py --worker 0             # parallel worker (see N2.bat)
  python scripts/n2_diagnostic.py --confirm FIRE         # serial single-process fallback
"""
import argparse
import contextlib
import datetime
import json
import os
import sys
import time
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

CAMPAIGN = ROOT / "runs/student_campaign_20260910_095428_89133ce2"
# Fixed name under the student_campaign_ prefix so the read-only monitor and the
# TUI discover it (both filter runs by that prefix) and resume is idempotent:
# rerunning the launcher simply continues this same directory.
RUN_NAME = "student_campaign_n2"

# Fresh band. The plan forbids reusing 80000-80099, which the completed matrix
# inspected. Every other band below is previously claimed by an earlier stage.
SEED_BASE = 81000
SEED_COUNT = 20
CLAIMED_BANDS = {                    # stage -> (base, last) from configs and history
    "baseline": (31000, 31019),
    "scan/mechanism": (32000, 32019),
    "confirmation": (33000, 33099),
    "local_confirmation": (34000, 34099),
    "student_matrix": (80000, 80099),
    "n2_diagnostic": (SEED_BASE, SEED_BASE + SEED_COUNT - 1),
}
MODE = "act_a0"
HOURS_PER_NODE = 2.0
TOTAL_CAP_H = 24.0
WORKER_RSS_GIB = 1.9                 # measured peak per worker, see reports/.../N1 audit

# Five supported goal locations: home plus the four +-20 mm target placements.
# +-20 mm is the band where the completed matrix showed the largest and most
# variable group contrasts, and it spans both axes.
LOCATIONS = ["home", "target_x_p020", "target_x_m020", "target_y_p020", "target_y_m020"]


def log(msg):
    print(f"[n2 {datetime.datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


def seed_audit():
    """Fail loudly if the N2 band touches any previously used band."""
    band = CLAIMED_BANDS["n2_diagnostic"]
    for name, other in CLAIMED_BANDS.items():
        if name == "n2_diagnostic":
            continue
        if not (band[1] < other[0] or band[0] > other[1]):
            raise SystemExit(f"SEED COLLISION: n2 band {band} overlaps {name} {other}")
    return band


def model_table():
    """Nine models, each with its registered selected checkpoint and its final one."""
    from spatial.core import read_json
    table = []
    for group in ("current_support", "random", "stratified"):
        for seed in (101, 202, 303):
            stem = f"{group}_{seed}"
            train_dir = CAMPAIGN / f"train_{stem}"
            terminal = read_json(train_dir / "terminal.json")
            selected = Path(terminal["checkpoint"])
            final = train_dir / "checkpoints" / "step_005000"
            if final != Path(terminal["last_checkpoint"]):
                raise SystemExit(f"{stem}: final is not last_checkpoint ({final} != {terminal['last_checkpoint']})")
            table.append({"stem": stem, "selected": selected, "final": final,
                          "selected_step": selected.name, "val_l1": terminal["validation_l1"]})
    return table


def node_map():
    """node id -> (model entry, role). Node ids are unique: stems never end in the role names."""
    return {f"{m['stem']}_{role}": (m, role) for m in model_table() for role in ("selected", "final")}


def catalog():
    from spatial.core import conditions
    by_id = {c["id"]: c for c in conditions()}
    missing = [c for c in LOCATIONS if c not in by_id]
    if missing:
        raise SystemExit(f"Unknown locations: {missing}")
    return [by_id[c] for c in LOCATIONS]


def preflight():
    band = seed_audit()
    log(f"seed audit ok: n2 band {band} collides with nothing")
    table = model_table()
    from spatial.student_train import verify_checkpoint
    log(f"{'model':22s} {'selected':14s} {'final':12s} val_l1")
    for m in table:
        for role in ("selected", "final"):
            verify_checkpoint(m[role])  # hash-verifies every file
        log(f"{m['stem']:22s} {m['selected_step']:14s} step_005000   {m['val_l1']:.5f}")
    import shutil
    free_gb = shutil.disk_usage(ROOT).free / 2**30
    log(f"disk free: {free_gb:.0f} GiB")
    if free_gb < 20:
        raise SystemExit("insufficient disk for preflight")
    n_nodes = len(node_map())
    log(f"plan: {n_nodes} nodes x {len(LOCATIONS)} locations x {SEED_COUNT} seeds "
        f"= {n_nodes * len(LOCATIONS) * SEED_COUNT} episodes, {MODE} only, cap {TOTAL_CAP_H:.0f} h")
    return table


def _alive(pid, created):
    """pid + creation-time liveness, the project's existing stale-lock idiom."""
    if not pid:
        return False
    try:
        import psutil
        p = psutil.Process(int(pid))
        if created is None:
            return True
        return abs(p.create_time() - float(created)) < 1.0
    except Exception:
        return False


def _identity():
    try:
        import psutil
        p = psutil.Process(os.getpid())
        return {"pid": p.pid, "created": p.create_time()}
    except Exception:
        return {"pid": os.getpid(), "created": None}


def control(run):
    """Global deadline anchored to a single launch session; fresh on each relaunch."""
    from spatial.core import read_json, write_json
    path = run / "control.json"
    now = time.time()
    try:
        ctl = read_json(path)
        if now < ctl["start"] + ctl["cap_s"]:
            return ctl
    except Exception:
        pass
    ctl = {"start": now, "cap_s": TOTAL_CAP_H * 3600,
           "locations": LOCATIONS, "mode": MODE, "seed_base": SEED_BASE,
           "seed_count": SEED_COUNT, "hours_per_node": HOURS_PER_NODE}
    write_json(path, ctl, root=ROOT, overwrite=True)
    return ctl


def remaining(run):
    try:
        ctl = control(run)
        return ctl["start"] + ctl["cap_s"] - time.time()
    except Exception:
        return 0.0


def claim(run, node):
    """Exclusive claim on a node; a claim from a dead process is reclaimed."""
    from spatial.core import read_json, atomic_bytes
    claims = run / "claims"
    claims.mkdir(parents=True, exist_ok=True)
    cf = claims / f"{node}.claim"

    def try_create():
        try:
            atomic_bytes(cf, json.dumps({**_identity(), "at": time.time()},
                                        ensure_ascii=False).encode("utf-8"),
                         root=ROOT, overwrite=False)
            return True
        except FileExistsError:
            return False

    if try_create():
        return True
    try:
        holder = read_json(cf)
        if not _alive(holder.get("pid"), holder.get("created")):
            cf.unlink(missing_ok=True)
            return try_create()
    except Exception:
        pass
    return False


def done(run, node):
    return (run / f"eval_{node}" / "gate.json").exists()


def next_node(run):
    """First not-finished node with no live holder, in deterministic order."""
    for node in node_map():
        if done(run, node):
            continue
        if (run / "claims" / f"{node}.claim").exists():
            try:
                from spatial.core import read_json
                holder = read_json(run / "claims" / f"{node}.claim")
                if _alive(holder.get("pid"), holder.get("created")):
                    continue
            except Exception:
                pass
        return node
    return None


def ram_guard(n_workers):
    """Warn (do not refuse) when free RAM cannot cover the requested workers."""
    try:
        import psutil
        avail = psutil.virtual_memory().available / 2**30
    except Exception:
        return
    need = WORKER_RSS_GIB * n_workers
    if avail < need:
        log(f"WARNING: free RAM {avail:.1f} GiB < {need:.1f} GiB needed for "
            f"{n_workers} workers; expect swapping. Close other applications "
            f"(ZCode alone holds ~1.1 GiB) or reduce workers.")
    else:
        log(f"RAM ok: {avail:.1f} GiB free for {n_workers} workers ({need:.1f} GiB)")


def register(run, wid, n_workers):
    """One live worker per slot. A duplicate launch exits rather than oversubscribing RAM."""
    from spatial.core import read_json, atomic_bytes
    reg = run / "workers"
    reg.mkdir(parents=True, exist_ok=True)
    live = []
    for f in sorted(reg.glob("*.json")):
        try:
            d = read_json(f)
            if _alive(d.get("pid"), d.get("created")):
                live.append(f)
            else:
                f.unlink(missing_ok=True)
        except Exception:
            f.unlink(missing_ok=True)
    if len(live) >= n_workers:
        raise SystemExit(f"{len(live)} worker(s) already running (capacity {n_workers}); "
                         "not starting another. To resume after a pause, just rerun the launcher.")
    atomic_bytes(reg / f"w{wid}_{os.getpid()}.json",
                 json.dumps({**_identity(), "wid": wid}, ensure_ascii=False).encode("utf-8"),
                 root=ROOT, overwrite=False)


def analyse(run):
    """Paired selected-vs-final contrast per model and condition, exact paired tests."""
    from spatial.student_eval import loaded_rows
    import collections
    rows = []
    for node in node_map():
        n = run / f"eval_{node}"
        if not (n / "gate.json").exists():
            continue
        for r in loaded_rows(n):
            rows.append({"model": node.rsplit("_", 1)[0], "role": node.rsplit("_", 1)[1],
                         **{k: r[k] for k in ("condition", "seed", "success", "valid")}})
    if len(rows) < 2:
        return rows, None
    # Pair on (model, condition, seed). A discordant pair counts for whichever
    # checkpoint alone succeeded; ties support neither. Exact paired sign test.
    keyed = collections.defaultdict(dict)
    for r in rows:
        if r["valid"]:
            keyed[(r["model"], r["condition"], r["seed"])][r["role"]] = bool(r["success"])
    per_cell = collections.defaultdict(lambda: {"final_wins": 0, "selected_wins": 0, "ties": 0})
    for (model, cond, _seed), roles in keyed.items():
        cell = per_cell[(model, cond)]
        if "selected" in roles and "final" in roles:
            if roles["final"] and not roles["selected"]:
                cell["final_wins"] += 1
            elif roles["selected"] and not roles["final"]:
                cell["selected_wins"] += 1
            else:
                cell["ties"] += 1
    from spatial.core import paired
    out = [{"model": model, "condition": cond, "final_wins": c["final_wins"],
            "selected_wins": c["selected_wins"], "ties": c["ties"],
            "p_exact": paired(c["final_wins"], c["selected_wins"])}
           for (model, cond), c in sorted(per_cell.items())]
    return rows, out


def maybe_report(run):
    """Only the worker that observes every node complete writes the report."""
    from spatial.core import atomic_bytes, read_json, write_json, write_csv
    nodes = list(node_map())
    if not all(done(run, n) for n in nodes):
        return False
    try:
        atomic_bytes(run / "report.lock", b"n2\n", root=ROOT, overwrite=False)
    except FileExistsError:
        return False
    rows, contrasts = analyse(run)
    write_csv(run / "n2_contrasts.csv", contrasts or [], root=ROOT)
    terminal = {"status": "COMPLETE" if contrasts else "PARTIAL",
                "episodes": len(rows), "contrasts": len(contrasts or []),
                "nodes": len(nodes),
                "finished": datetime.datetime.now(datetime.timezone.utc).isoformat()}
    write_json(run / "terminal.json", terminal, root=ROOT, overwrite=True)
    log(f"report written: {terminal['episodes']} episodes, {terminal['contrasts']} contrasts")
    for c in (contrasts or [])[:9]:
        log(f"  {c['model']} {c['condition']}: final {c['final_wins']} vs selected "
            f"{c['selected_wins']} (ties {c['ties']}) p={c['p_exact']:.3f}")
    return True


def beat(run, node, row, status="RUNNING"):
    """Run-level heartbeat: mirrors the active node's progress plus the stage
    name. This is what the read-only monitor, the TUI and the auto-start
    watchdog read, so they see live activity without touching N2 internals."""
    from spatial.core import write_json
    out = dict(row) if row else {"completed": 0, "expected": 0}
    out.update(status=status, stage=f"eval_{node}", attempt="n2")
    write_json(run / "heartbeat.json", out, root=ROOT, overwrite=True)


def mark(run, status, error=None):
    from spatial.core import write_json
    d = {"status": status, "stage": "n2", "error": error or ""}
    write_json(run / "status.json", d, root=ROOT, overwrite=True)


def run_worker(run, wid, n_workers):
    from spatial.core import write_json
    from spatial.student_eval import evaluate
    from spatial.runtime import Paused, ProjectLock
    run.mkdir(parents=True, exist_ok=True)
    ctl = control(run)
    register(run, wid, n_workers)
    if wid == 0:
        ram_guard(n_workers)
        log(f"run: {run} | cap {TOTAL_CAP_H:.0f} h | {len(node_map())} nodes")
    cat = catalog()
    nmap = node_map()
    nodes = list(nmap)
    # Worker 0 holds the project lock for the whole run so the TUI reports an
    # active task, [P] pause reaches the workers via the STOP marker, and a
    # second launch is refused instead of oversubscribing the GPU/RAM.
    with ProjectLock(run) if wid == 0 else _null():
        try:
            while True:
                if remaining(run) <= 0:
                    log(f"worker {wid}: total cap reached, exiting")
                    break
                node = next_node(run)
                if node is None:
                    log(f"worker {wid}: no remaining nodes")
                    break
                if not claim(run, node):
                    continue
                m, role = nmap[node]
                log(f"worker {wid}: {node} ({m[role].name})")

                def on_progress(row, _node=node):
                    beat(run, _node, row)

                try:
                    evaluate(run / f"eval_{node}", m[role], cat, [MODE], SEED_BASE, SEED_COUNT,
                             max_steps=1000, hours=HOURS_PER_NODE, progress=on_progress)
                except Paused:
                    beat(run, node, None, status="PAUSED")
                    mark(run, "PAUSED", "STOP requested")
                    log(f"worker {wid}: STOP requested, exiting at node boundary")
                    return
                except Exception as exc:
                    log(f"worker {wid}: node {node} failed: {exc!r}")
            if wid == 0:
                # Hold the lock until every in-flight node is done, even if this
                # worker ran out of nodes while another is still evaluating.
                while not all(done(run, n) for n in nodes):
                    if remaining(run) <= 0 or (ROOT / "STOP").exists():
                        break
                    time.sleep(15)
                if not (ROOT / "STOP").exists():
                    beat(run, nodes[-1], None, status="COMPLETE")
        except Exception as exc:
            mark(run, "FAILED", repr(exc))
            raise
    if maybe_report(run):
        log(f"worker {wid}: all nodes complete, report written")


@contextlib.contextmanager
def _null():
    yield


def status(run):
    from spatial.core import read_json
    nmap = node_map()
    print(f"run: {run}")
    try:
        ctl = read_json(run / "control.json")
        left = ctl["start"] + ctl["cap_s"] - time.time()
        print(f"cap: {max(0, left) / 3600:.1f} h remaining of {ctl['cap_s'] / 3600:.0f} h")
    except Exception:
        print("control.json missing; run has not started")
    done_n = [n for n in nmap if done(run, n)]
    print(f"nodes: {len(done_n)}/{len(nmap)} complete")
    for n in nmap:
        mark = "PASS" if done(run, n) else ("claimed" if (run / "claims" / f"{n}.claim").exists() else "pending")
        hb = run / f"eval_{n}" / "heartbeat.json"
        extra = ""
        if hb.exists():
            try:
                h = read_json(hb)
                extra = f" {h.get('completed', 0)}/{h.get('expected', 0)}"
            except Exception:
                pass
        print(f"  {n:28s} {mark}{extra}")
    if (run / "terminal.json").exists():
        print("terminal:", read_json(run / "terminal.json"))
    if (run / "n2_contrasts.csv").exists():
        import csv
        print("\ncontrasts:")
        with open(run / "n2_contrasts.csv", encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                print(f"  {row['model']:22s} {row['condition']:16s} "
                      f"final {row['final_wins']:>2s} vs selected {row['selected_wins']:>2s} "
                      f"p={float(row['p_exact']):.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preflight", action="store_true")
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--confirm", default=None)
    ap.add_argument("--worker", type=int, default=None)
    ap.add_argument("--n-workers", type=int, default=2)
    ap.add_argument("--run", default=str(ROOT / "runs" / RUN_NAME))
    args = ap.parse_args()
    run = ROOT / args.run

    if args.status:
        status(run)
        return
    if args.preflight:
        preflight()
        log("preflight complete; no evaluation performed")
        return

    if args.worker is not None:
        run_worker(run, args.worker, max(1, args.n_workers))
        return

    if args.confirm != "FIRE":
        raise SystemExit("pass --confirm FIRE to evaluate serially, --worker N to run "
                         "parallel, or --preflight / --status to inspect")

    # Serial fallback (single process, all nodes).
    from spatial.student_eval import evaluate
    from spatial.runtime import Paused
    preflight()
    run.mkdir(parents=True, exist_ok=True)
    cat = catalog()
    nmap = node_map()
    deadline = time.monotonic() + TOTAL_CAP_H * 3600
    for node in nmap:
        if done(run, node):
            continue
        if time.monotonic() > deadline:
            log("TOTAL CAP REACHED; remaining nodes deferred")
            break
        m, role = nmap[node]
        log(f"serial: {node} ({m[role].name})")
        try:
            evaluate(run / f"eval_{node}", m[role], cat, [MODE], SEED_BASE, SEED_COUNT,
                     max_steps=1000, hours=HOURS_PER_NODE)
        except Paused:
            log("STOP requested; exiting at node boundary")
            return
    maybe_report(run)


if __name__ == "__main__":
    main()
