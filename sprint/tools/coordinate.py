"""Deterministic coordinator step for one sprint pull request (runs in GitHub Actions).

    python3 -B sprint/tools/coordinate.py --pr 13 [--dry-run]

Reads the delivery from the pull-request head without executing it, runs the acceptance tool,
then claims the step by updating sprint/state.json on main, and only then comments, merges,
dispatches the next packages and opens needs-human issues. Safe to run from several places. `decide` is pure and unit-tested; `main` is I/O.
"""
import argparse
import base64
import datetime
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from sprint.tools import accept as acc, next as nxt  # noqa: E402

TITLE = re.compile(r"^\[sprint/[A-Za-z0-9_-]+\]\s+([A-Z]+[0-9]+[a-z]?)\b")


def brief_path(package, pipeline):
    return f"{pipeline['lanes'][package['lane']]['dir']}/BRIEF.md"


def decide(state, pipeline, pr, result, units=0.0, now="", usd=0.0):
    """Return (new_state, actions) for one acceptance result. Pure."""
    packages = {p["id"]: p for p in pipeline["packages"]}
    state = json.loads(json.dumps(state))
    for key, default in (("accepted", []), ("in_flight", {}), ("blocked", {}), ("revise_counts", {}),
                         ("escalations", []), ("last_pr", {}), ("pending_dispatch", {}), ("last_verdict", {})):
        state.setdefault(key, default)
    state.setdefault("colab", {}).setdefault("used", {})
    package = packages[pr["package"]]
    pid, lane, executor = package["id"], package["lane"], package.get("executor", package["lane"])
    actions = []

    def comment(number, body):
        actions.append({"type": "comment", "pr": number, "body": body})

    def escalate(title, body):
        actions.append({"type": "issue", "title": f"[needs-human] {title}", "body": body})
        state["escalations"].append({"package": pid, "title": title, "utc": now})

    seen = state["last_verdict"].get(pid)
    if seen == {"sha": pr["sha"], "verdict": result["verdict"]}:
        return state, []  # same commit, same verdict: already handled
    if pid in state["accepted"]:
        comment(pr["number"], f"[COORDINATOR] {pid} 已验收过。下一个工作包请另开 PR。")
        return state, actions
    missing = [d for d in package["deps"] if d not in state["accepted"]]
    if missing:
        comment(pr["number"], f"[COORDINATOR] WAIT：{pid} 依赖的 {', '.join(missing)} 尚未验收，暂不裁决。")
        state["last_verdict"][pid] = {"sha": pr["sha"], "verdict": result["verdict"]}
        return state, actions
    state["last_verdict"][pid] = {"sha": pr["sha"], "verdict": result["verdict"]}
    state["last_pr"][executor] = pr["number"]
    failed = [f"- `{c['check']}`：{c['detail']}" for c in result["checks"] if not c["ok"]]
    gate = result.get("gate")
    gate_line = f"\n判定门 {gate['gate']}：**{gate['overall']}**" if gate else ""

    if result["verdict"] == "REVISE":
        count = state["revise_counts"].get(pid, 0) + 1
        state["revise_counts"][pid] = count
        if count >= 3:
            state["blocked"][pid] = "three revisions"
            state["in_flight"].pop(pid, None)
            escalate(f"{pid} 连续三次未通过验收", f"PR #{pr['number']}。未通过的检查：\n" + "\n".join(failed))
            comment(pr["number"], f"[COORDINATOR] ESCALATE：{pid} 第三次未通过，已开人工事项，请停下等待。")
        else:
            comment(pr["number"], f"[COORDINATOR] REVISE（第 {count} 次）\n" + "\n".join(failed)
                    + "\n\n修改后推送到本 PR 即可，会自动重新验收。")
        return state, actions

    if result["verdict"] == "ESCALATE":
        state["blocked"][pid] = (gate or {}).get("overall", "budget or gate")
        state["in_flight"].pop(pid, None)
        detail = json.dumps(gate, ensure_ascii=False, indent=1) if gate else "\n".join(failed)
        escalate(f"{pid} 需要人工决定" + (f"（判定门 {gate['gate']}：{gate['overall']}）" if gate else ""),
                 f"PR #{pr['number']} 未合入。\n\n```\n{detail}\n```\n\n其他执行线照常推进。请架构师或用户在本事项回复决定。")
        comment(pr["number"], f"[COORDINATOR] ESCALATE{gate_line}\n" + "\n".join(failed)
                + "\n\n本 PR 不合入，已开人工事项。请停下等待，不要自行修改设计。")
        return state, actions

    # ACCEPT
    state["accepted"].append(pid)
    for key in ("in_flight", "blocked", "pending_dispatch"):
        state[key].pop(pid, None)
    used = state["colab"]["used"]
    used[lane] = round(used.get(lane, 0) + float(units or 0), 3)
    hold = False
    cap = pipeline["lanes"][lane].get("colab_cap", 0)
    balance = state["colab"].get("balance_last")
    remaining = None if balance is None else balance - sum(used.values())
    if cap and used[lane] > cap:
        hold = True
        escalate(f"{lane} 线 Colab 累计 {used[lane]} 超过上限 {cap}", "已暂停派发需要 Colab 的工作包，请决定是否追加额度。")
    elif (remaining is not None and pipeline["limits"].get("colab_reserve_units") is not None
          and remaining < pipeline["limits"]["colab_reserve_units"]):
        hold = True
        escalate(f"Colab 余额估计只剩 {remaining:.1f}", "低于保留线，已暂停派发需要 Colab 的工作包。")
    spent = state.setdefault("vultr", {}).setdefault("used", {})
    spent[lane] = round(spent.get(lane, 0) + float(usd or 0), 2)
    stop_usd = (pipeline["limits"].get("vultr") or {}).get("stop_usd")
    usd_hold = stop_usd is not None and sum(spent.values()) >= stop_usd
    if usd_hold:
        escalate(f"Vultr 累计 {sum(spent.values()):.2f} 美元，达到停派线 {stop_usd}",
                 "已暂停派发需要 Vultr 的工作包。请确认所有实例已删除，再决定是否继续。")
    plan = nxt.plan(state["accepted"], state["in_flight"], state["blocked"], pipeline)
    ready = [r for r in plan["ready"] if not (hold and r["colab_cap"]) and not (usd_hold and r["usd_cap"])]
    mine = [r for r in ready if r["executor"] == executor]
    line = "暂无，等待派发"
    if mine:
        nxt_pkg = packages[mine[0]["id"]]
        line = (f"**{nxt_pkg['id']}**（任务书 `{brief_path(nxt_pkg, pipeline)}`）。先把最新 `main` 合并进你的分支，"
                "一个包一个 PR，标题 `[sprint/<线>] <包号>: <一句话>`")
        state["in_flight"][nxt_pkg["id"]] = executor
    comment(pr["number"], f"[COORDINATOR] ACCEPT：{pid} 通过验收，正在合入。{gate_line}\n\n下一个工作包：{line}"
            "\n\n交付下一个包时，开好 PR 后可在一份干净的 `origin/main` 检出里运行 "
            "`python3 -B sprint/tools/coordinate.py --pr <PR号>` 直接触发验收，不必等人。")
    actions.append({"type": "merge", "pr": pr["number"]})
    for r in ready:
        if r["executor"] == executor:
            continue
        state["in_flight"][r["id"]] = r["executor"]
        state["pending_dispatch"][r["id"]] = {"executor": r["executor"], "since_utc": now}
        target = state["last_pr"].get(r["executor"])
        if target:
            comment(target, f"[COORDINATOR] 下一个工作包：**{r['id']}**（任务书 `{brief_path(packages[r['id']], pipeline)}`）。"
                            "先把最新 `main` 合并进你的分支，另开一个 PR 交付。")
    if plan["done"]:
        escalate("冲刺交付完成，等待作者信息与投稿决定",
                 "全部工作包已验收。交付物在 `sprint/lanes/paper/`。请提供作者信息、选定期刊、决定是否做实机验收。")
    elif not ready and not state["in_flight"]:
        escalate("没有可派发的工作包", "未完成的工作包都在等待人工事项，请查看未结的 [needs-human] 事项。")
    return state, actions


def status_markdown(state, pipeline):
    rows = []
    for p in pipeline["packages"]:
        pid = p["id"]
        status = ("已验收" if pid in state["accepted"] else f"受阻：{state['blocked'][pid]}" if pid in state["blocked"]
                  else "进行中" if pid in state["in_flight"] else "未开始")
        rows.append(f"| {pid} | {p.get('executor', p['lane'])} | {(p.get('gate') or {}).get('name', '')} | {status} |")
    used = state["colab"]["used"]
    lines = ["# 冲刺状态板", "", f"自动生成，更新于 {state.get('updated_utc', '')}。机器可读版本是 `state.json`。", "",
             "| 工作包 | 执行 | 判定门 | 状态 |", "|---|---|---|---|", *rows, "",
             f"Colab：上次实测余额 {state['colab'].get('balance_last')}，冲刺已用 "
             + "、".join(f"{k} {v}" for k, v in sorted(used.items())) + "。", "",
             "Vultr：已验收工作包累计 "
             + ("、".join(f"{k} {v}" for k, v in sorted(state.get("vultr", {}).get("used", {}).items())) or "0")
             + f" 美元，停派线 {(pipeline['limits'].get('vultr') or {}).get('stop_usd')}。", "",
             "人工事项：" + ("无" if not state["escalations"] else "")]
    for e in state["escalations"]:  # entries written by hand may be bare issue numbers
        if isinstance(e, dict):
            lines.append(f"- {e.get('utc', '')} {e.get('package', '')}：{e.get('title', '')}")
        else:
            lines.append(f"- 事项 #{e}")
    return "\n".join(lines) + "\n"


def sh(*cmd, check=True):
    return subprocess.run(cmd, cwd=ROOT, check=check, capture_output=True, text=True)


def remote_file(repo, path):
    """Current text and blob id of a file on main."""
    data = json.loads(sh("gh", "api", f"repos/{repo}/contents/{path}?ref=main").stdout)
    return base64.b64decode(data["content"]).decode(), data["sha"]


def put_file(repo, path, text, message, blob):
    """Write a file on main only if it still has blob id `blob` (compare-and-swap)."""
    content = base64.b64encode(text.encode()).decode()
    return sh("gh", "api", "-X", "PUT", f"repos/{repo}/contents/{path}", "-f", f"message={message}",
              "-f", f"content={content}", "-f", "branch=main", "-f", f"sha={blob}", check=False).returncode == 0


def rollback(fresh, before, after, package_id, pipeline, units, usd=0.0):
    """Withdraw an acceptance whose merge failed, keeping unrelated updates in `fresh`."""
    package = {p["id"]: p for p in pipeline["packages"]}[package_id]
    lane, executor = package["lane"], package.get("executor", package["lane"])
    if package_id in fresh.get("accepted", []):
        fresh["accepted"].remove(package_id)
    fresh.get("last_verdict", {}).pop(package_id, None)
    for dispatched in set(after.get("in_flight", {})) - set(before.get("in_flight", {})):
        fresh.get("in_flight", {}).pop(dispatched, None)
        fresh.get("pending_dispatch", {}).pop(dispatched, None)
    fresh.setdefault("in_flight", {})[package_id] = executor
    used = fresh.get("colab", {}).get("used", {})
    if lane in used:
        used[lane] = round(used[lane] - float(units or 0), 3)
    spent = fresh.get("vultr", {}).get("used", {})
    if lane in spent:
        spent[lane] = round(spent[lane] - float(usd or 0), 2)
    return fresh


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--pr", required=True, type=int)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    repo = os.environ.get("GITHUB_REPOSITORY", "smartlotus/doastra-devin")
    if shutil.which("gh") is None or sh("gh", "auth", "status", check=False).returncode:
        raise SystemExit("gh CLI missing or not authenticated here; announce the delivery on the "
                         "control pull request instead and let the coordinator run this step")
    info = json.loads(sh("gh", "pr", "view", str(args.pr), "--repo", repo, "--json",
                         "number,title,state,isDraft,headRefOid").stdout)
    match = TITLE.match(info["title"])
    pipeline, packages = acc.load_pipeline()
    if info["state"] != "OPEN" or info["isDraft"] or not match or match.group(1) not in packages:
        print(f"skip PR #{args.pr}: state={info['state']} draft={info['isDraft']} title={info['title']!r}")
        return
    ref = f"refs/remotes/pr/{args.pr}"
    sh("git", "fetch", "--no-tags", "origin", f"+refs/pull/{args.pr}/head:{ref}")
    changed = [x for x in sh("gh", "pr", "diff", str(args.pr), "--repo", repo, "--name-only").stdout.split("\n") if x]
    source = acc.Source(head=ref)
    result = acc.accept(match.group(1), source, changed, pipeline=(pipeline, packages))
    lane_dir = pipeline["lanes"][packages[match.group(1)]["lane"]]["dir"]
    units = usd = 0.0
    try:
        cost = json.loads(source.read(f"{lane_dir}/reports/{match.group(1)}.json"))["cost"]
        units, usd = cost["colab_units_used"], cost.get("vultr_usd", 0.0)
    except Exception:  # noqa: BLE001 - a missing cost is already a failed check
        pass
    now = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    pr = {"number": args.pr, "package": match.group(1), "sha": info["headRefOid"]}
    # Recovery: the package is already recorded as accepted but its pull request is still open
    # (an earlier run claimed the state and then failed, or the lane pushed fixes afterwards).
    if pr["package"] in json.loads(remote_file(repo, "sprint/state.json")[0]).get("accepted", []):
        print(json.dumps({"verdict": result["verdict"], "recovery": True}, ensure_ascii=False))
        if args.dry_run:
            return
        if result["verdict"] == "ACCEPT":
            sh("gh", "pr", "comment", str(args.pr), "--repo", repo, "--body",
               f"[COORDINATOR] ACCEPT：{pr['package']} 已验收，补做合入。", check=False)
            sh("gh", "pr", "merge", str(args.pr), "--repo", repo, "--merge")
        else:
            failed = "\n".join(f"- `{c['check']}`：{c['detail']}" for c in result["checks"] if not c["ok"])
            sh("gh", "pr", "comment", str(args.pr), "--repo", repo, "--body",
               f"[COORDINATOR] REVISE：{pr['package']} 验收后的新提交未通过检查，修好后重新推送。\n{failed}", check=False)
        return
    # Claim first: the state file on main is updated with a compare-and-swap on its blob id, so
    # when several runners see the same delivery exactly one of them goes on to act.
    for _ in range(5):
        text, blob = remote_file(repo, "sprint/state.json")
        state = json.loads(text)
        new_state, actions = decide(state, pipeline, pr, result, units, now, usd)
        print(json.dumps({"verdict": result["verdict"], "gate": result.get("gate"), "actions": actions},
                         ensure_ascii=False, indent=1))
        if not actions and new_state == state:
            # Someone else (usually the workflow) already handled this commit. Tell the caller
            # what to do next, so a lane running this step itself is never left without an answer.
            package = packages[pr["package"]]
            executor = package.get("executor", package["lane"])
            mine = sorted(k for k, v in state.get("in_flight", {}).items() if v == executor)
            print(json.dumps({"already_handled": True, "accepted": pr["package"] in state.get("accepted", []),
                              "your_next_packages": mine}, ensure_ascii=False))
            return
        if args.dry_run:
            return
        new_state["updated_utc"] = now
        message = f"coordinator: {pr['package']} {result['verdict']}"
        if put_file(repo, "sprint/state.json", json.dumps(new_state, ensure_ascii=False, indent=1) + "\n", message, blob):
            break
    else:
        raise SystemExit("could not claim the sprint state on main")
    try:  # the status board is a convenience; it must never stop the comment and the merge
        put_file(repo, "sprint/STATUS.md", status_markdown(new_state, pipeline), message,
                 remote_file(repo, "sprint/STATUS.md")[1])
    except Exception as exc:  # noqa: BLE001
        print(f"status board not updated: {exc}")
    owner = repo.split("/")[0]
    for action in actions:
        if action["type"] == "comment":  # a failed comment must not prevent the merge
            sh("gh", "pr", "comment", str(action["pr"]), "--repo", repo, "--body", action["body"], check=False)
        elif action["type"] == "issue":
            sh("gh", "issue", "create", "--repo", repo, "--title", action["title"], "--body", action["body"],
               "--assignee", owner, check=False)
        elif action["type"] == "merge":
            merged = sh("gh", "pr", "merge", str(action["pr"]), "--repo", repo, "--merge", check=False)
            if merged.returncode and json.loads(sh("gh", "pr", "view", str(action["pr"]), "--repo", repo,
                                                   "--json", "state").stdout)["state"] != "MERGED":
                fresh, blob = remote_file(repo, "sprint/state.json")
                undone = rollback(json.loads(fresh), state, new_state, pr["package"], pipeline, units, usd)
                put_file(repo, "sprint/state.json", json.dumps(undone, ensure_ascii=False, indent=1) + "\n",
                         f"coordinator: {pr['package']} merge failed, acceptance withdrawn", blob)
                sh("gh", "pr", "comment", str(action["pr"]), "--repo", repo, "--body",
                   "[COORDINATOR] 合入失败，验收已撤回（多半是与 `main` 冲突）。请把最新 `main` 合并进分支后重新推送，"
                   "会重新验收。\n\n```\n" + merged.stderr[-600:] + "\n```")
                raise SystemExit("merge failed; acceptance withdrawn")


if __name__ == "__main__":
    main()
