"""Standalone read-only live monitor v3. Independent of src/spatial so it never
touches the frozen code fingerprint. Rich student-matrix rendering: training
progress with loss trend, eval pace/ETA, per-condition breakdown, system
resources, and a hang alarm when the heartbeat goes stale."""
import ctypes
import glob
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "runs"
STAGES = [("nano", "神经预演"), ("expert_qualification", "专家资格"), ("baseline", "固定基线"),
          ("scan", "空间扫描"), ("mechanism", "机制对照"), ("confirmation", "独立确认"),
          ("expert_collection", "专家数据")]
LABELS = {"READY": "待发车", "RUNNING": "运行中", "PAUSE_REQUESTED": "已请求暂停",
          "PAUSED": "已暂停", "FAILED": "失败（存在更新的事件见上方状态行）", "COMPLETE": "已完成",
          "COMPLETE_WITH_RESOURCE_LIMITATION": "完成，有资源限制", "INTERRUPTED": "进程已退出/需检查"}
MON = {"train_hist": [], "ep": {}, "sys": (0, None), "last_lines": 0}
HANG_ALARM_S = 600


def read_json(path):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def process_alive(pid, created=None):
    try:
        import psutil
        p = psutil.Process(int(pid))
        return created is None or abs(p.create_time() - created) < .01
    except Exception:
        return False


def lock_live(lock):
    return bool(lock.get("pid") and process_alive(lock["pid"], lock.get("created")))


def duration(seconds):
    seconds = max(0, int(seconds or 0))
    h, seconds = divmod(seconds, 3600)
    m, s = divmod(seconds, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def human_eta(seconds):
    if seconds is None or seconds <= 0 or seconds > 3600 * 24 * 30:
        return "—"
    m, s = divmod(int(seconds), 60)
    h, m = divmod(m, 60)
    if h:
        return f"约{h}小时{m:02d}分"
    if m:
        return f"约{m}分{s:02d}秒"
    return f"约{s}秒"


RUN_PREFIXES = ("campaign_", "expert_collection_", "student_campaign_", "student_pilot_")
STAGE_PREFIXES = ('n9', "n3_", "n4_", "n5_", "n6", "n7_", "n8")


def lock_run():
    """The run the campaign lock currently points at, or None."""
    lock = read_json(ROOT / ".runtime" / "campaign.lock") or {}
    target = lock.get("run")
    if not target:
        return None
    path = Path(target)
    return path if path.is_dir() else None


def stage_managed_elsewhere(run):
    """N-series stages are rendered by the pipeline monitor, not by this campaign monitor.

    `snapshot` below reads status.json and configs/research.json, which only the original campaign
    writes. Silently falling back to an old campaign directory is what made a live N7 stage look
    like nothing was running, so the pointer is explicit instead.
    """
    return bool(run) and run.name.startswith(STAGE_PREFIXES)


def pick_run():
    lock = lock_run()
    if lock is not None and lock.name.startswith(STAGE_PREFIXES):
        return lock
    runs = [p for p in RUNS.glob("*") if p.is_dir() and p.name.startswith(RUN_PREFIXES)]
    runs.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    if runs:
        return runs[0]
    return lock


def predicted(run):
    cfg = read_json(ROOT / "configs" / "research.json").get("config", read_json(ROOT / "configs" / "research.json"))
    b, s, m, c = cfg.get("baseline", {}), cfg.get("scan", {}), cfg.get("mechanism", {}), cfg.get("confirmation", {})
    spec = read_json(ROOT / "configs" / "expert_collection.json")
    expert = (38 * (spec.get("train_per_condition", 4) + spec.get("validation_per_condition", 1)
                    + spec.get("test_per_condition", 1)) + spec.get("home_train_count", 24)
              - spec.get("train_per_condition", 4))
    return {"nano": 16, "expert_qualification": 4,
            "baseline": 4 * b.get("count", 20) * b.get("repeats", 3),
            "scan": 38 * 2 * s.get("count", 20) * s.get("repeats", 1),
            "mechanism": 13 * 2 * m.get("count", 20) * m.get("repeats", 1),
            "confirmation": 2 * c.get("count", 100) * c.get("max_conditions", 7),
            "expert_collection": expert}


def system_info():
    now = time.time()
    if now - MON["sys"][0] < 6:
        return MON["sys"][1]
    try:
        g = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,temperature.gpu",
                            "--format=csv,noheader,nounits"], capture_output=True, text=True,
                           timeout=8).stdout.strip().replace("\n", " / ")
        gpu = f"GPU {g.split(',')[0].strip()}% {g.split(',')[1].strip()}MiB {g.split(',')[2].strip()}°C" if "," in g else "GPU n/a"
    except Exception:
        gpu = "GPU n/a"
    try:
        import psutil
        vm = psutil.virtual_memory()
        ram = f"RAM余{vm.available / 2**30:.1f}GB"
        if vm.available / 2**30 < 1.5:
            ram = f"⚠️RAM余仅{vm.available / 2**30:.1f}GB"
        disk = f"磁盘余{psutil.disk_usage(str(ROOT)).free / 2**30:.0f}GB"
    except Exception as exc:
        ram = disk = f"ERR:{repr(exc)[:50]}"
    val = f"{gpu} | {ram} | {disk}"
    MON["sys"] = (now, val)
    return val


def node_episode_stats(node):
    """Incrementally parse new episode JSONs; cache per node."""
    st = MON["ep"].setdefault(str(node), {"seen": set(), "bycond": {}, "byvar": {},
                                          "succ": 0, "n": 0, "done_times": []})
    for p in glob.glob(os.path.join(str(node), "episodes", "*.json")):
        if p in st["seen"]:
            continue
        st["seen"].add(p)
        d = read_json(p)
        if not d:
            continue
        cond = d.get("condition")
        cid = cond.get("id") if isinstance(cond, dict) else str(cond)
        var = d.get("variant", "—")
        s = int(bool(d.get("success")))
        st["bycond"].setdefault(cid, [0, 0])
        st["bycond"][cid][0] += s
        st["bycond"][cid][1] += 1
        st["byvar"].setdefault(var, [0, 0])
        st["byvar"][var][0] += s
        st["byvar"][var][1] += 1
        st["succ"] += s
        st["n"] += 1
        st["done_times"].append(os.path.getmtime(p))
    st["done_times"] = st["done_times"][-400:]
    return st


def pace_eta(st, expected):
    """Pace over the trailing contiguous completions (gaps >=5min — pauses,
    restarts, hangs — are excluded) and ETA for the node."""
    times = sorted(st["done_times"])
    if expected <= 0 or len(times) < 2:
        return None, None
    tail = [times[-1]]
    for i in range(len(times) - 2, -1, -1):
        if times[i + 1] - times[i] > 300:
            break
        tail.append(times[i])
        if len(tail) >= 300:
            break
    if len(tail) < 2:
        return None, None
    tail.reverse()
    rate = (tail[-1] - tail[0]) / (len(tail) - 1)  # seconds per episode
    remaining = max(0, expected - st["n"])
    return rate, remaining * rate


def student_block(run, hb, state, current):
    cfg = read_json(ROOT / "configs" / "student.json")
    cfg = cfg.get("config", cfg)
    groups = cfg.get("groups", [])
    seeds = cfg.get("train_seeds", [])
    students = [(g, s) for g in groups for s in seeds]
    labels = {"prepare": "数据准备", "pilot_initial": "小试·未训练评估", "pilot_train": "小试·训练",
              "pilot_eval": "小试·训练后评估", "local_confirmation": "基线参照臂(3变体×300)"}
    out = [f"{'节点':<30}{'进度':>18}{'成功':>12}{'耗时':>12}   状态"]
    nodes = sorted([c for c in run.iterdir() if c.is_dir()], key=lambda p: p.stat().st_mtime)
    total_succ = 0
    train_done = 0
    for nd in nodes:
        gate = read_json(nd / "gate.json")
        el = read_json(nd / "elapsed.json")
        seconds = el.get("elapsed_s", el.get("seconds", 0.))
        st = node_episode_stats(nd)
        name = nd.name
        is_current = name == current and state == "RUNNING"
        if is_current and "updates" in hb:
            prog = f"{hb.get('updates', 0)}/{hb.get('total_updates', '?')} upd"
            st_label = "RUN"
            succ_out = f"loss {hb.get('loss', 0):.3f}"
        else:
            jobs = read_json(nd / "jobs.json")
            jobs = jobs.get("jobs", []) if isinstance(jobs, dict) else jobs
            expected = len(jobs) if jobs else st["n"]
            prog = f"{st['n']}/{expected}"
            succ_out = str(st["succ"]) if st["n"] else "—"
            st_label = "PASS" if gate.get("verdict") == "PASS" else "RUN" if is_current else ("部分" if st["n"] else ("完成" if seconds else "PENDING"))
        label = labels.get(name, name.replace("train_", "训练[").replace("eval_", "评估[") + ("]" if name.startswith(("train_", "eval_")) else ""))
        out.append(f"{label:<30}{prog:>18}{succ_out:>12}{duration(seconds):>12}   {st_label}")
        total_succ += st["succ"]
        if name.startswith("train_") and not is_current and (gate.get("verdict") == "PASS" or seconds > 60):
            train_done += 1
    out.append("-" * 150)
    # 当前节点深度信息
    nd = run / current
    if nd.is_dir() and nd.name.startswith("eval_"):
        st = node_episode_stats(nd)
        jobs = read_json(nd / "jobs.json")
        jobs = jobs.get("jobs", []) if isinstance(jobs, dict) else jobs
        expected = len(jobs) if jobs else max(st["n"], 1)
        rate, eta = pace_eta(st, expected)
        rate_s = f"{rate:.1f}秒/集" if rate else "—"
        succ_pct = f"{st['succ'] / max(1, st['n']):.1%}" if st["n"] else "—"
        out.append(f"评估详情: 已评估 {st['n']}/{expected}  成功率 {succ_pct}  近30分钟节奏 {rate_s}  预计剩余 {human_eta(eta)}")
        byvar = " | ".join(f"{v} {sv[0]}/{sv[1]}={sv[0] / max(1, sv[1]):.0%}" for v, sv in sorted(st["byvar"].items()))
        if byvar:
            out.append("分变体: " + byvar)
        bycond = " | ".join(f"{c} {sv[0] / max(1, sv[1]):.0%}({sv[1]})" for c, sv in sorted(st["bycond"].items()))
        if bycond:
            out.append("分条件: " + bycond)
    if nd.is_dir() and nd.name.startswith("train_") and "updates" in hb:
        hist = MON["train_hist"]
        if not hist or hb.get("updates") != hist[-1][1]:
            hist.append((time.time(), hb.get("updates", 0), hb.get("loss")))
        MON["train_hist"] = hist[-30:]
        rate = None
        if len(hist) >= 2:
            dt = hist[-1][0] - hist[0][0]
            du = hist[-1][1] - hist[0][1]
            if dt > 5 and du > 0:
                rate = du / dt
        trend = " → ".join(f"{x[2]:.2f}" for x in hist[-6:] if x[2] is not None)
        if rate:
            out.append(f"训练速度: {rate:.1f} 次/秒  预计剩余 {human_eta((hb.get('total_updates', 0) - hb.get('updates', 0)) / rate)}  loss趋势: {trend}")
    done_pairs = [1 for g, s in students if f"train_{g}_{s}" != current and (run / f"train_{g}_{s}").exists()]
    cur = [(g, s) for g, s in students if f"train_{g}_{s}" == current]
    mat = f"矩阵进度: {len(done_pairs)}/{len(students)} 学生已训练"
    if cur:
        mat += f"，正在训练: {cur[0][0]}/{cur[0][1]}（组={cur[0][0]} 种子={cur[0][1]}）"
    mat += f"；本 run 累计评估成功 {total_succ} 集"
    out.append(mat)
    return out


def n2_block(run, hb, state, current):
    """N2 selected-vs-final checkpoint diagnostic: one row per node, plus the
    running contrast between the two checkpoint roles."""
    nodes = sorted([c for c in run.iterdir()
                    if c.is_dir() and c.name.startswith("eval_")],
                   key=lambda p: p.stat().st_mtime)
    out = [f"{'节点':<32}{'进度':>14}{'成功/有效':>14}{'耗时':>12}   状态"]
    agg = {"selected": [0, 0], "final": [0, 0]}
    for nd in nodes:
        gate = read_json(nd / "gate.json")
        el = read_json(nd / "elapsed.json")
        seconds = el.get("elapsed_s", el.get("seconds", 0.))
        st = node_episode_stats(nd)
        jobs = read_json(nd / "jobs.json")
        jobs = jobs.get("jobs", []) if isinstance(jobs, dict) else jobs
        expected = len(jobs) if jobs else st["n"]
        is_current = nd.name == current and state == "RUNNING"
        prog = f"{st['n']}/{expected}"
        succ = f"{st['succ']}/{st['n']}" if st["n"] else "—"
        if gate.get("verdict") == "PASS":
            st_label = "PASS"
        elif is_current:
            st_label = "RUN"
        elif st["n"]:
            st_label = "部分"
        else:
            st_label = "PENDING"
        label = nd.name.replace("eval_", "")
        out.append(f"{label:<32}{prog:>14}{succ:>14}{duration(seconds):>12}   {st_label}")
        role = ("selected" if nd.name.endswith("_selected")
                else "final" if nd.name.endswith("_final") else None)
        if role:
            agg[role][0] += st["succ"]
            agg[role][1] += st["n"]
    out.append("-" * 150)
    nd = run / current if current else None
    if nd.is_dir():
        st = node_episode_stats(nd)
        jobs = read_json(nd / "jobs.json")
        jobs = jobs.get("jobs", []) if isinstance(jobs, dict) else jobs
        expected = len(jobs) if jobs else max(st["n"], 1)
        rate, eta = pace_eta(st, expected)
        if st["n"]:
            out.append(f"当前节点: {nd.name}  {st['n']}/{expected}  成功率 "
                       f"{st['succ'] / st['n']:.1%}  节奏 {rate:.1f}秒/集" if rate else
                       f"当前节点: {nd.name}  {st['n']}/{expected}")
            if eta:
                out.append(f"  本节点预计剩余 {human_eta(eta)}")
            bycond = " | ".join(f"{c} {sv[0] / max(1, sv[1]):.0%}({sv[1]})"
                                for c, sv in sorted(st["bycond"].items()))
            if bycond:
                out.append("  分条件: " + bycond)
    def _fmt(pair):
        return f"{pair[0]}/{pair[1]}" + (f"={pair[0] / pair[1]:.1%}" if pair[1] else "")
    out.append(f"对照汇总: 选中步 {_fmt(agg['selected'])}   vs   最终步 {_fmt(agg['final'])}"
               "   （成对符号检验在 terminal.json 完成后写入 n2_contrasts.csv）")
    return out


def snapshot():
    run = pick_run()
    if run is None:
        return ["没有找到任何正式运行目录。"]
    if stage_managed_elsewhere(run):
        stage = run.name.split('_')[0].upper()
        return [f"当前活动运行是 {run.name}（N 系列阶段），本监控只渲染最初的 campaign 结构。",
                f"看它请用：  监控{stage}.bat"
                f"   或  python -B scripts\\n6c_monitor.py --run runs\\{run.name}",
                f"锁: {json.dumps(read_json(ROOT / '.runtime' / 'campaign.lock'), ensure_ascii=False)[:120]}"]
    hb_path = run / "heartbeat.json"
    hb = read_json(hb_path)
    lock = read_json(ROOT / ".runtime" / "campaign.lock")
    status = read_json(run / "status.json")
    terminal = read_json(run / "terminal.json")
    stop = (ROOT / "STOP").exists()
    live = lock_live(lock) and lock.get("run") == str(run)
    hb_age = max(0, time.time() - hb_path.stat().st_mtime) if hb_path.exists() else None
    hb_running = hb.get("status") == "RUNNING" and hb_age is not None and hb_age < 180
    if live and hb_running:
        state = "PAUSE_REQUESTED" if stop else "RUNNING"
    elif hb_running:
        state = "PAUSE_REQUESTED" if stop else "RUNNING"
    elif terminal:
        state = terminal.get("status", "COMPLETE")
    elif status:
        state = "FAILED" if not stop else "PAUSE_REQUESTED"
    else:
        state = "READY"
    lines = ["DOASTRA / LIVE MONITOR（独立只读监控 v3）",
             f"状态: {LABELS.get(state, state)}   心跳: {'未产生' if hb_age is None else f'{hb_age:.0f}秒前'}"
             f"   锁进程: {'存活' if lock_live(lock) else '无/已退出'}   STOP标记: {'有' if stop else '无'}",
             f"运行: {run.name}   尝试: {hb.get('attempt', '—')[:8]}"]
    if state == "RUNNING":
        if "updates" in hb:
            lines.append(f"当前: {hb.get('stage', '—')}  训练中")
        else:
            lines.append(f"当前: {hb.get('stage', '—')}  {hb.get('variant', '—')}  {hb.get('condition', '—')}"
                         f"  seed={hb.get('seed', '—')}  本集步数={hb.get('episode_steps', '—')}/{hb.get('episode_limit', '—')}"
                         f"  本集耗时={hb.get('episode_wall_s', 0):.0f}s")
    if hb_age is not None and state == "RUNNING" and hb_age > HANG_ALARM_S:
        lines.append(f"⚠️⚠️ 疑似卡死: 心跳已 {hb_age / 60:.1f} 分钟未更新（正常每集完成即刷新）。"
                     f"处置: 杀掉训练进程后从检测点重新发车，已落盘数据不受影响。")
    if status and status.get("status") == "FAILED" and state == "RUNNING":
        lines.append("注: 存在旧的 FAILED 记录（已被成功恢复取代），见 attempts/ 存档。")
    if status and status.get("error") and state not in ("RUNNING", "PAUSE_REQUESTED"):
        err = str(status["error"]).replace("\n", " ")
        lines.append("错误: " + err[:180])
    lines.append("系统: " + system_info())
    lines.append("-" * 150)
    if run.name == "student_campaign_n2":
        lines.extend(n2_block(run, hb, state, current=hb.get("stage", "")))
        return lines
    if run.name.startswith("student_"):
        lines.extend(student_block(run, hb, state, current=hb.get("stage", "")))
        return lines
    lines.append(f"{'阶段':<14}{'已落盘/计划':>14}{'成功/有效':>14}{'耗时':>12}   状态")
    total_done = total_expected = 0
    current = hb.get("stage", "")
    preds = predicted(run)
    for stage, label in STAGES:
        base = run / stage
        gate = read_json(base / "gate.json")
        if stage.startswith("expert"):
            jobs = read_json(base / "manifest.json").get("jobs", []) if base.exists() else []
            recs_dir, key = "receipts", "quality"
        else:
            jobs = read_json(base / "jobs.json")
            if isinstance(jobs, dict):
                jobs = jobs.get("jobs", [])
            recs_dir, key = "episodes", None
        known = bool(jobs)
        expected = len(jobs) if known else preds.get(stage, 0)
        records = []
        if base.exists():
            rec_dir = base / recs_dir
            if not any(rec_dir.glob("*.json")):
                rec_dir = base / "episodes"
            records = [r for r in (read_json(p) for p in rec_dir.glob("*.json")) if r]
        done = len(records)
        if key:
            good = sum(bool(r.get(key, {}).get("accepted")) for r in records)
            valid = done
        else:
            valid = sum(bool(r.get("valid")) for r in records)
            good = sum(bool(r.get("success")) and bool(r.get("valid")) for r in records)
        el = read_json(base / "elapsed.json")
        seconds = el.get("elapsed_s", el.get("seconds", 0.))
        if gate.get("verdict") == "PASS":
            st = "PASS"
        elif current == stage and state == "RUNNING":
            st = "RUN"
        elif done:
            st = "部分"
        else:
            st = "PENDING"
        total_done += done if known else 0
        total_expected += expected if known else 0
        lines.append(f"{label:<14}{f'{done}/{expected}':>14}{f'{good}/{valid}':>14}{duration(seconds):>12}   {st}")
    if total_expected:
        ratio = min(1, total_done / total_expected)
        bar = "#" * int(ratio * 40) + "-" * (40 - int(ratio * 40))
        lines.append("-" * 150)
        lines.append(f"总进度(已冻结阶段): [{bar}] {total_done}/{total_expected} = {ratio:.1%}")
    return lines


def main():
    if os.name == "nt":
        ctypes.windll.kernel32.SetConsoleOutputCP(65001)
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    while True:
        try:
            text = "\n".join(snapshot())
        except Exception as exc:
            text = "监控读取失败: " + repr(exc)
        sys.stdout.write("\x1b[H\x1b[2J" + text + "\n\n(Ctrl+C 或关闭窗口退出；本窗口只读，不影响训练进程)\n")
        sys.stdout.flush()
        time.sleep(2)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
