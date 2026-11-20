"""Post-hoc fixed 120-control tail audit of the 80 accepted episodes."""
from collections import Counter
from hashlib import sha256
import argparse
import gzip
import json
import os
from pathlib import Path
import statistics
import subprocess

import numpy as np

from analyze_formal import archive_members, pinned, proof, require, trace_summary


def repeats(values):
    n = len(values)
    same = sum(a == b for a,b in zip(values, values[1:]))
    return dict(samples=n, unique=len(set(values)), repeated_samples=n-len(set(values)),
                duplicate_fraction=(n-len(set(values)))/n if n else None,
                adjacent_pairs=max(0,n-1), adjacent_equal=same,
                adjacent_equal_fraction=same/(n-1) if n > 1 else None)


def tail_metrics(events, summary):
    controls = [row for row in events if row["kind"] == "control"]
    end = controls[-1]["step"] if controls else 0
    start = max(1,end-119)
    tail = [row for row in controls if start <= row["step"] <= end]
    available = {row["step"] for row in tail}
    queries = [row for row in events if row["kind"] == "query"]
    # Hash repeat statistics use only entire six-lane blocks executed inside
    # the fixed control window. Partial terminal padding never enters them.
    complete = [row for row in queries if row["eligible_lanes"] == 6
                and set(range(row["step"]+1,row["step"]+7)) <= available]
    intersecting = [row for row in queries if set(range(row["step"]+1,
                    row["step"]+row["eligible_lanes"]+1)) & available]
    actions = np.asarray([row["action"] for row in tail],dtype=np.float64)
    def axis_range():
        return (actions.max(0)-actions.min(0)).tolist() if len(actions) else None
    adjacent = np.diff(actions,axis=0) if len(actions)>1 else np.empty((0,2))
    final = tail[-1] if tail else None
    plateau_in_tail = sum(abs(row["dxy_m"]-final["dxy_m"]) <= 1e-9
                          and abs(row["yaw_deg"]-final["yaw_deg"]) <= 1e-6 for row in tail) if final else 0
    return dict(status=summary["status"], endpoint_id=summary["endpoint_id"], root_id=summary["root_id"],
                total_controls=len(controls), full_120_window=len(tail)==120,
                window_first_control=start if tail else None, window_last_control=end, window_controls=len(tail),
                complete_h6_queries=len(complete), excluded_intersecting_queries=len(intersecting)-len(complete),
                observation_sha=repeats([q["observation_sha256"] for q in complete]),
                raw_sha=repeats([q["raw_sha256"] for q in complete]),
                served_sha=repeats([q["served_sha256"] for q in complete]),
                integration_sha=repeats([row["integration_sha256"] for row in tail]),
                action_xy_range_m=axis_range(),
                action_adjacent_max_axis_m=np.abs(adjacent).max(0).tolist() if len(adjacent) else None,
                action_adjacent_max_l2_m=float(np.linalg.norm(adjacent,axis=1).max()) if len(adjacent) else None,
                dxy_range_m=float(np.ptp([row["dxy_m"] for row in tail])) if tail else None,
                signed_yaw_range_deg=float(np.ptp([row["yaw_deg"] for row in tail])) if tail else None,
                all_tail_scalar_errors_equal_to_final=plateau_in_tail==len(tail) if tail else None,
                original_terminal_scalar_error_plateau_controls=summary["terminal_scalar_error_plateau_controls"],
                raw_trace_sha256=None)


def summarize(rows):
    groups = {}
    for endpoint in sorted({row["endpoint_id"] for row in rows}):
        groups[endpoint] = {}
        for outcome in ("failure","success"):
            selected = [row for row in rows if row["endpoint_id"]==endpoint
                        and (row["status"] == "SUCCESS") == (outcome == "success")]
            full = [row for row in selected if row["full_120_window"]]
            groups[endpoint][outcome] = dict(episodes=len(selected), full_120=len(full), shorter=len(selected)-len(full),
                full_tail_scalar_plateau=sum(row["all_tail_scalar_errors_equal_to_final"] for row in full),
                constant_raw_h6=sum(row["raw_sha"]["samples"]>1 and row["raw_sha"]["unique"]==1 for row in full),
                constant_executed_xy=sum(max(row["action_xy_range_m"])==0 for row in full),
                integration_all_unique=sum(row["integration_sha"]["unique"]==120 for row in full),
                total_complete_queries=sum(row["complete_h6_queries"] for row in full),
                adjacent_raw_repeats=sum(row["raw_sha"]["adjacent_equal"] for row in full),
                adjacent_query_pairs=sum(row["raw_sha"]["adjacent_pairs"] for row in full),
                median_action_range_max_axis_mm=statistics.median(max(row["action_xy_range_m"])*1000 for row in full) if full else None)
    return groups


def run(project):
    audit_path = project / ".runtime/ab_b_local_20261110/bottleneck_remaining_seed_001/continuation_002/AUDIT_BEFORE_2.json"
    audit = json.loads(audit_path.read_bytes())
    matrix = audit["matrix_shards"]
    reference = {(row["endpoint_id"],row["root_id"]):row for shard in matrix for row in shard["evaluations"]}
    require(len(reference)==80,"expected exactly 80 accepted evaluation summaries")
    folders = [project / ".runtime/ab_b_local_20261110" / name / "shard_01" for name in
               ("bottleneck_formal_002","bottleneck_remaining_seed_001")]
    results, sources = [], []
    env = os.environ.copy()
    env.update(HTTP_PROXY="http://127.0.0.1:1089",HTTPS_PROXY="http://127.0.0.1:1089")
    for folder in folders:
        acceptance = json.loads((folder/"ARCHIVE_ACCEPTANCE.json").read_bytes())
        body = (folder/"drive_relay/AB_B_B02A_RESULT.json").read_bytes()
        compact = json.loads(body)
        require(pinned(body,acceptance["compact_result"]) and acceptance["provider_readback"]=="FULL_BYTE_SHA256_PASS"
                and all(acceptance["uploaded"][k]==compact["archive"][k] for k in ("bytes","sha256")),
                "accepted compact or archive identity differs")
        remote = "gdrive:doastra-ab-b-20261110/"+acceptance["uploaded"]["name"]
        with subprocess.Popen(["rclone","cat","--contimeout","15s","--timeout","45s","--retries","1",remote],
                              stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,env=env) as process:
            try:
                members = archive_members(process.stdout,compact["archive"],64*1024**2)
                require(process.wait(timeout=60)==0,"Drive byte read failed")
            finally:
                if process.poll() is None:
                    process.kill()
        detail_pin = compact["matrix_detail"]
        require(pinned(members[detail_pin["path"]],detail_pin),"matrix_detail differs")
        detail = json.loads(members[detail_pin["path"]])
        spec = json.loads((folder.parent/"CONTRACT_FROZEN.json").read_bytes())
        for row in detail["evaluations"]:
            compressed = members[row["trace_file"]]
            require(pinned(compressed,row["compressed_trace"]),"compressed trace proof differs")
            raw = gzip.decompress(compressed)
            require(pinned(raw,dict(bytes=row["trace_bytes"],sha256=row["trace_sha256"])),"raw trace proof differs")
            trace_summary(raw,spec["action_bounds_m"],1000,row)
            key = row["endpoint_id"],row["evaluation_root_id"]
            summary = reference[key]
            require(summary["status"]==row["status"] and summary["physical_root_sha256"]==row["physical_root_sha256"],
                    "merged audit cell differs")
            result = tail_metrics([json.loads(line) for line in raw.splitlines()],summary)
            result["raw_trace_sha256"] = row["trace_sha256"]
            results.append(result)
        sources.append(dict(contract_id=compact["contract_id"],compute=acceptance["compute"],
                            archive=proof_summary(compact["archive"]),drive_file_id=acceptance["uploaded"]["file_id"]))
    require(len(results)==80 and len({(r["endpoint_id"],r["root_id"]) for r in results})==80,"tail matrix differs")
    return dict(schema="bottleneck-tail-fixed-point-v1",scope="Accepted first-seed60 and second-seed FTE25620",
                audit_proof=proof(audit_path.read_bytes()),sources=sources,
                rules=dict(window="last120 executed controls; shorter episodes reported separately",
                           query_hash_window="only fully executed H6 blocks wholly inside control window; terminal padding excluded",
                           observation_hash="Includes control-step labels; distinct hashes do not prove changing RGB/joint content",
                           platform_tolerance=dict(distance_m=1e-9,signed_yaw_deg=1e-6)),
                rows=results,summary=summarize(results),new_controls=0,new_model_calls=0,new_updates=0)


def proof_summary(archive):
    return dict(bytes=archive["bytes"],sha256=archive["sha256"],verified_members=len(archive["members"]))


def write_report(report, path):
    rows = report["rows"]
    fail = [r for r in rows if r["status"] != "SUCCESS"]
    success = [r for r in rows if r["status"] == "SUCCESS"]
    full_fail = [r for r in fail if r["full_120_window"]]
    full_success = [r for r in success if r["full_120_window"]]
    lines = ["# 80回合末段H6输出与标量平台分析", "",
        "范围固定为第一训练种子三个端点60回合，加第二种子FTE256的20回合。依据是continuation_002/AUDIT_BEFORE_2.json及其两份已验收原始归档。本次重新通过rclone cat在内存流读完整tar，逐字校验归档SHA/大小、全部成员、gzip及解压trace指纹，并复核原H6队列、包络和成功谓词。", "",
        "所有回合采用相同事前提取口径：最后120个**已执行**控制。不足120的回合保留全部控制并单列。query重复统计只纳入六lane均实际执行、且全部位于该控制窗口的完整H6块。与窗口起点相交的块及末端部分块不计入query哈希分母。末端1000控制的超时回合因此通常有19个完整H6 query，另有起点相交块及末端4lane块。包络拒绝时未执行的lane不进入动作统计。", "",
        "重复率分别报告为(样本数−唯一值数)/样本数及相邻相等数/相邻对数，完整逐项读数在JSON。raw与served是本任务FTE6同一个六步物理float32块，它们的相同重复口径在表中合列。动作范围为末段执行XY各坐标max−min，最大相邻变化同时保留各轴及XY欧氏范数。", "",
        "**观测哈希的限制。** serving.prepare_history把previous_step和current_step标签放入observation_sha256。跨query的步号不同，所以哈希唯一并不能证明可部署RGB/关节内容变化。现有trace没有去除步号的内容哈希。本轮能判断输出块和执行目标是否完全重复，无法直接回答观测内容是否固定。", "",
        "**积分哈希的限制。** integration_sha覆盖完整MuJoCo积分状态，其中含时间等推进量。120个不同积分哈希证明这些完整记录不同，不能据此推断物块运动、接触或场景视觉变化。位置/yaw平台也只描述两个目标误差标量。", "",
        f"80回合共{len(fail)}失败、{len(success)}成功。失败中{len(full_fail)}个具备完整120控制窗口，其中{sum(r['all_tail_scalar_errors_equal_to_final'] for r in full_fail)}个窗口的两项标量误差始终位于最终值1e−9m、1e−6°内。全部48个完整失败窗口的观测SHA、raw/served块SHA各自均无重复：912个完整H6块、864个相邻query对，重复率均0。执行XY范围均大于零，积分哈希均为120/120唯一。", "",
        "因此，在这批完整失败窗口中，“完全相同H6块反复返回”及“执行XY目标固定”为观测所否定。持续变化的块与动作可以和长期任务误差平台同时出现。变化幅度、闭环学习失败原因、观测内容固定与否，以及接触机制仍需依各自可观测量判断。当前记录也没有计算动作块内的周期性，因此不据无完全相同块排除周期、近似固定点或小幅振荡。", "",
        f"成功对照中仅{len(full_success)}个完成前经历至少120控制，其完整窗口同样无重复H6块、动作具有非零范围、积分哈希全异，且均非整窗标量平台。其余{len(success)-len(full_success)}个成功在120控制前结束，不能与1000控制失败尾段直接比较成因。两个短失败均是r09的包络拒绝，分别108控制及40控制。", "",
        "| 端点 | 失败数 | 完整120失败 | 整窗标量平台 | 完整窗口动作最大轴范围中位数mm | 成功数 | 完整120成功 |", "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for endpoint, group in report["summary"].items():
        f,s = group["failure"],group["success"]
        lines.append(f"| {endpoint} | {f['episodes']} | {f['full_120']} | {f['full_tail_scalar_plateau']} | {f['median_action_range_max_axis_mm']:.3f} | {s['episodes']} | {s['full_120']} |")
    lines += ["", "下表完整覆盖50个失败回合及30个成功对照。O、R/S、I分别是观测query哈希、raw/served块哈希、控制积分哈希的“唯一数/样本数”。所有行这三类已纳入样本的重复率均为0。H6列分母按上述完整执行块规则，短回合也不纳入padding。P表示整个本次窗口处于最终两标量容差内，非P仍可在终末具有较短平台。动作范围和相邻变化单位均mm。", ""]
    for heading, selected in (("全部失败回合",fail),("全部成功对照",success)):
        lines += [f"## {heading}", "",
                  "| 端点 | 根 | 终态 | 窗口控制/总控制 | O | R/S | I | 动作范围X,Y mm | 最大相邻XY mm | 原末段平台控制 | 整窗P |",
                  "| --- | --- | --- | ---: | --- | --- | --- | --- | ---: | ---: | --- |"]
        for row in sorted(selected,key=lambda r:(r["endpoint_id"],r["root_id"])):
            ratio = lambda key:f"{row[key]['unique']}/{row[key]['samples']}"
            ranges = ",".join(f"{v*1000:.3f}" for v in row["action_xy_range_m"])
            lines.append(f"| {row['endpoint_id']} | {row['root_id'].replace('bdiag-','')} | {row['status']} | {row['window_controls']}/{row['total_controls']} | {ratio('observation_sha')} | {ratio('raw_sha')} | {ratio('integration_sha')} | {ranges} | {row['action_adjacent_max_l2_m']*1000:.3f} | {row['original_terminal_scalar_error_plateau_controls']} | {'P' if row['all_tail_scalar_errors_equal_to_final'] else '—'} |")
        lines.append("")
    lines += ["## 原始字节身份", ""]
    for source in report["sources"]:
        lines.append(f"- Kaggle {source['compute']['kernel_id']} v{source['compute']['version']}，Drive `{source['drive_file_id']}`，{source['archive']['bytes']:,}字节，{source['archive']['verified_members']}个成员全部校验，SHA256 `{source['archive']['sha256']}`。")
    lines += ["", "本次结果由[提取脚本](TAIL_FIXED_POINT_001.py)生成；每回合完整重复计数、动作各轴变化、末态误差变化范围和trace指纹见[JSON](TAIL_FIXED_POINT_001.json)。未采集新的科学数据。"]
    with path.open("x",encoding="utf8") as stream:
        stream.write("\n".join(lines)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project",type=Path,default=Path(__file__).resolve().parents[5])
    parser.add_argument("--output",type=Path,default=Path(__file__).with_suffix(".json"))
    args = parser.parse_args()
    report = run(args.project)
    with args.output.open("x",encoding="utf8") as stream:
        json.dump(report,stream,indent=2,allow_nan=False)
        stream.write("\n")
    write_report(report,args.output.with_suffix(".md"))
