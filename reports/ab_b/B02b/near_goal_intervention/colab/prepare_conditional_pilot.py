"""Bind the approved successor to the independently timed Colab evidence."""
import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
from math import ceil, isfinite
from pathlib import Path
import sys
import time

import operate_native_prefix as operator


RUN_ID = "near_goal_conditional_feasibility_001"
RATE_LIMIT = 4.0
CLOSEOUT_SECONDS = 240
SESSION_HEADROOM_SECONDS = 120
ROOT_COUNT = 8
CONFIGS = {"default": None, "two": 2, "four": 4}
LIMITS = dict(resets=8, controls=8000, physics_steps=400000, fte_queries=1342,
              native_policy_queries=1342, teacher_queries=0, teacher_nfe=0, optimizer_updates=0)
HOME = operator.RUNTIME / RUN_ID
PLAN = HOME / "PILOT_PLAN_001.json"


def proof(path):
    return operator.relay.proof(Path(path).read_bytes())


def timing(profile):
    assert profile["status"] == "COLAB_RENDER_PROFILE_INDEPENDENTLY_AUDITED"
    assert profile["release"]["status"] == "RELEASE_CONFIRMED"
    assert profile["prospective_outcomes_opened"] == 0 and profile["host"]["available_cpu_count"] > 0
    variants = profile["profiles"]
    assert set(variants) == set(CONFIGS)
    assert all(item["maximum_difference_m"] == 0 for item in variants.values())
    chosen = profile["best_observed_configuration"]
    estimate = variants[chosen]["projected_root_seconds"]
    assert estimate == profile["min_projected_root_seconds"] and isfinite(estimate) and estimate > 0
    native_seconds = max(2918, 60*ceil((estimate+SESSION_HEADROOM_SECONDS)/60))
    lease_seconds = native_seconds + CLOSEOUT_SECONDS
    if lease_seconds > 5400:
        raise ValueError("The timed successor does not fit one bounded archive renewal")
    return dict(configuration=chosen, render_threads=CONFIGS[chosen], observed_cpu_count=profile["host"]["available_cpu_count"],
                projected_root_seconds=estimate, active_seconds=native_seconds, lease_seconds=lease_seconds,
                setup_including_native_seconds=variants[chosen]["setup_including_native_seconds"],
                closeout_seconds=CLOSEOUT_SECONDS, startup_time_headroom_seconds=SESSION_HEADROOM_SECONDS,
                eight_root_lease_seconds=ROOT_COUNT*lease_seconds, max_rate_cu_hour=RATE_LIMIT,
                minimum_colab_balance_cu=ROOT_COUNT*lease_seconds*RATE_LIMIT/3600+3)


def build():
    paths = {
        "profile": operator.RUNTIME/"near_goal_colab_render_profile_001/INDEPENDENT_AUDIT.json",
        "conditional": operator.RUNTIME/"near_goal_conditional_exclusion_001/INDEPENDENT_AUDIT.json",
        "roots": operator.RUNTIME/"near_goal_prospective_root_seal_001/INDEPENDENT_AUDIT.json",
        "reflected": operator.RUNTIME/"near_goal_colab_reflected_formal_001/INDEPENDENT_AUDIT.json",
        "causal": operator.RUNTIME/"near_goal_colab_causal_prefix_001/INDEPENDENT_AUDIT.json",
    }
    data = {key: operator.read(path) for key, path in paths.items()}
    limits = timing(data["profile"])
    excluded = data["conditional"]
    assert excluded["status"] == "CONDITIONAL_RECONSTRUCTIONS_COMPARED" and excluded["collisions"] == []
    assert excluded["unknown_original_states"] == excluded["archived_vetoes"] == 50
    assert excluded["comparison_count"] == 8400 and excluded["prospective_outcomes_opened"] == 0
    roots = data["roots"]
    assert excluded["sealed_records"] == roots["full_native_records"]
    assert [len([row for row in roots["roots"] if row["cohort"] == cohort]) for cohort in
            ("feasibility", "validation", "confirmation")] == [8, 32, 128]
    feasible = [row for row in roots["roots"] if row["cohort"] == "feasibility"]
    assert [row["reset_seed"] for row in feasible] == list(range(2068111800, 2068111808))
    assert data["reflected"]["opposite_successes"] == 1 and data["causal"]["maximum_difference_m"] == 0
    assert data["causal"]["status"] == "CAUSAL_PREFIX_INDEPENDENTLY_VERIFIED"
    assert roots["act"]["unknown"] == ["2036103200/home/24_7101", "2036103204/home/24_7101"]
    original = operator.ROOT/"plans/20261118_recovery_execution/prospective_pilot_v1/PILOT_CONTRACT_001.md"
    old = proof(original)
    assert old["sha256"] == "28b33e912dd479e8a2ec111d8240e749704d98ba9fdbe11a026b6ed359007920"
    return dict(status="CONDITIONAL_FEASIBILITY_FROZEN_BEFORE_OUTCOMES",
                frozen_utc=datetime.now(timezone.utc).isoformat(),
                authority="User selected the separate conditional pilot on 2026-11-20",
                former_v1=old, former_v1_physical_admission=False, physical_scope="CONDITIONAL_VETO_ONLY",
                unknown_original_g03_g04=50, prospective_outcomes_at_freeze=0, preserved_act_unknown=roots["act"]["unknown"],
                timing=limits, roots=feasible, endpoints=roots["model_checkpoints"],
                paired_cells=64, denominator=ROOT_COUNT,
                per_root_caps=LIMITS, total_caps={key: value*ROOT_COUNT for key, value in LIMITS.items()},
                primary="fixed_sibling minus original within physical root and model seed",
                fourth_arm="fixed_reflected", automatic_replay=False,
                input_proofs={key: proof(path) for key, path in paths.items()})


def packet_for(plan, index, original):
    assert 1 <= index <= ROOT_COUNT
    runtime = original["runtime"]
    paths = operator.HERE.parent/"prospective"
    programs = dict(original["programs"])
    programs["near_goal_intervention.py"] = (paths/"pilot_native_worker.py").read_text(encoding="utf-8")
    for name in ("pilot_matrix.py", "pilot_episode.py", "pilot_policies.py", "seal_roots_worker.py"):
        programs[name] = (paths/name).read_text(encoding="utf-8")
    for name, program in programs.items():
        compile(program, name, "exec")
    config = plan["timing"]
    indexes = runtime["shards"][0]["endpoint_indexes"]
    assert [runtime["endpoints"][slot] for slot in indexes] == plan["endpoints"]
    spec = dict(runtime, schema="ab-b-conditional-feasibility-native-v1", execution_enabled=True,
                maximum_roots=1, root=plan["roots"][index-1], limits=LIMITS, automatic_replay=False,
                admission=dict(conditional_vetoes_passed=True, timing_admitted=True, original_hidden_states_unknown=50,
                               prospective_outcomes_at_freeze=0, preserved_act_unknown=plan["preserved_act_unknown"],
                               render_threads=config["render_threads"], minimum_cpus=config["observed_cpu_count"]),
                programs_sha256={name: sha256(value.encode()).hexdigest() for name, value in programs.items()},
                shards=[dict(runtime["shards"][0], limits=LIMITS, active_seconds=config["active_seconds"],
                             lease_seconds=config["lease_seconds"])])
    for name in ("contract_id", "cases", "original_cuts"):
        spec.pop(name, None)
    result = dict(status="COLAB_CONDITIONAL_PILOT_PACKET", runtime=spec, setup=original["setup"], programs=programs,
                  root_index=index, batch_input_pin=sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest())
    spec["contract_id"] = sha256(json.dumps(result, sort_keys=True, separators=(",", ":"),
                                           allow_nan=False).encode()).hexdigest()
    return result


def freeze():
    if HOME.exists() or any((path/"STOP").exists() for path in (operator.ROOT, operator.RUNTIME)):
        raise RuntimeError("A frozen pilot or STOP requires reconciliation")
    result = build()
    account = operator.transport.account(operator.ROOT/".runtime/colab_cli_20261020/private/token.json", allow_post=False)
    usage = account.get_consumption_user_info()
    balance = float(usage.paid_compute_units_balance)
    if account.list_assignments() or balance < result["timing"]["minimum_colab_balance_cu"]:
        raise ValueError("The complete bounded feasibility batch is not funded by the idle account")
    result["account_at_freeze"] = dict(balance_cu=balance, assignments=0, epoch=time.time())
    HOME.mkdir()
    operator.record(PLAN, result)
    print(json.dumps(dict(status=result["status"], plan=proof(PLAN), timing=result["timing"])))


def start_root(index, transport_retry=False):
    from scripts.colab_maintenance_20261021.runtime.windows_guard_v1 import launch

    plan = operator.read(PLAN)
    operator.select_pilot(index, transport_retry)
    if operator.RUN.exists() or any((path/"STOP").exists() for path in (operator.ROOT, operator.RUNTIME, HOME)):
        raise RuntimeError("A root attempt or STOP requires reconciliation")
    for i in range(1, index):
        previous = root_result_path(i)
        result = operator.read(previous/"INDEPENDENT_AUDIT.json")
        if result["release"]["status"] != "RELEASE_CONFIRMED" or not result["time_caps_pass"]:
            raise ValueError("Earlier root closeout or registered cost requires reconciliation")
    profile = operator.RUNTIME/"near_goal_colab_render_profile_001"
    profile_packet = operator.read(profile/"RENDER_PROFILE_PACKET_001.json")
    prior = operator.read(profile/"COLAB_CONTRACT_001.json")
    assert prior["worker_config"]["packet_sha256"] == proof(profile/"RENDER_PROFILE_PACKET_001.json")["sha256"]
    packet = packet_for(plan, index, profile_packet)
    earlier_spent = unopened_transport_cost(index) if transport_retry else 0
    predecessor = HOME/f"root_{index:02d}"
    if transport_retry:
        assert packet == operator.read(predecessor/"PILOT_ROOT_PACKET_001.json")
    config = prior["worker_config"]
    drive = operator.relay.drive_session(operator.ROOT)
    operator.relay.probe_folder(drive, config["storage"]["folder_id"], "doastra-ab-b-20261110")
    with drive.request("GET", f"{operator.relay.DRIVE}/generateIds", params=dict(count=1, space="drive", type="files")) as response:
        archive_id, = response.json()["ids"]
    operator.RUN.mkdir()
    operator.record(operator.PACKET, packet)
    timing = plan["timing"]
    run_id = f"{RUN_ID}_r{index:02d}" + ("_t02" if transport_retry else "")
    config = dict(config, contract_id=packet["runtime"]["contract_id"], packet_sha256=proof(operator.PACKET)["sha256"],
                  native_active_seconds=timing["active_seconds"], operation_caps=LIMITS,
                  projected_root_seconds=timing["projected_root_seconds"],
                  setup_including_native_seconds=timing["setup_including_native_seconds"],
                  closeout_seconds=CLOSEOUT_SECONDS, storage=dict(config["storage"], id=archive_id,
                  name=f"AB_B_CONDITIONAL_FEASIBILITY_001_R{index:02d}.tar"))
    sources = {name: pin for name, pin in prior["sources"].items() if not name.endswith("RENDER_PROFILE_PACKET_001.json")}
    files = [operator.HERE/name for name in ("prepare_conditional_pilot.py", "operate_native_prefix.py",
                                              "qualify_native.py", "native_prefix_entry.py", "pilot_archive_access.py")]
    files += [operator.HERE.parent/"prospective"/name for name in ("pilot_native_worker.py", "pilot_episode.py",
               "pilot_matrix.py", "pilot_policies.py", "seal_roots_worker.py")]
    files += [PLAN, operator.PACKET, profile/"RENDER_PROFILE_PACKET_001.json", profile/"INDEPENDENT_AUDIT.json"]
    if transport_retry:
        files += [predecessor/name for name in ("INTENT.json", "STAGE_FAILURE.json", "CONTROLLER_FINAL.json", "GUARD_CLOSEOUT.json")]
    for path in files:
        sources[path.relative_to(operator.ROOT).as_posix()] = proof(path)
    leased = timing["lease_seconds"] - ceil(earlier_spent)
    scoped = dict(status="COLAB_CONDITIONAL_ROOT_FROZEN", run_id=run_id, root_index=index,
                  alias=f"doastra-ab-b-colab-conditional-20261120-r{index:02d}"+("-t02" if transport_retry else ""),
                  latest_start_epoch=time.time()+900, predecessor_transport_seconds=earlier_spent,
                  owner_thread=prior["owner_thread"], authorization=plan["authority"], frozen_utc=datetime.now(timezone.utc).isoformat(),
                  lease_seconds=leased, closeout_seconds=CLOSEOUT_SECONDS, maximum_account_rate_cu_hour=RATE_LIMIT,
                  cu_reserve=((ROOT_COUNT-index)*timing["lease_seconds"]+leased)*RATE_LIMIT/3600+3,
                  ticket_sha256=prior["ticket_sha256"],
                  worker_config=config, shared_transaction=prior["shared_transaction"], maximum_assignments=1,
                  automatic_replay=False, limits=LIMITS, sources=sources, timing=timing)
    operator.record(operator.SCOPE, scoped)
    operator.verify_scope()
    argv = [sys.executable, "-B", str(operator.HERE/"operate_native_prefix.py"), "--pilot-root", str(index)]
    if transport_retry:
        argv.append("--pilot-transport-retry")
    launch_spec = operator.RUN/"LAUNCH_SPEC.json"
    operator.record(launch_spec, dict(run=str(operator.RUN), controller_command=argv, closeout_command=argv+["--closeout"],
                   cwd=str(operator.ROOT), stop_path=str(operator.RUNTIME/"STOP"), stop_grace_seconds=15,
                   closeout_timeout_seconds=150))
    owner = launch(launch_spec)
    print(json.dumps(dict(status="PILOT_ROOT_GUARD_STARTED", run=run_id, owner=owner,
                          contract_id=config["contract_id"], lease_seconds=leased)))


def unopened_transport_cost(index):
    path = HOME/f"root_{index:02d}"
    released = operator.read(path/"CONTROLLER_FINAL.json")["release"]
    closed = operator.read(path/"GUARD_CLOSEOUT.json")["release"]
    failure = operator.read(path/"STAGE_FAILURE.json")
    if (released["status"] != "RELEASE_CONFIRMED" or closed["status"] != "RELEASE_CONFIRMED"
            or failure["phase"] != "CONTENTS_PUT"
            or any((path/name).exists() for name in ("STAGE_VERIFIED.json", "WORKER_OPENED.json", "WORKER_PID.json"))):
        raise ValueError("A proven unopened and released transport failure is required")
    payment = released["absence_observed_epoch"] - operator.read(path/"INTENT.json")["requested_epoch"]
    if not 0 < payment < 180:
        raise ValueError("Original transport cost falls outside the bounded recovery allowance")
    return payment


def root_result_path(index):
    primary = HOME/f"root_{index:02d}"
    alternate = HOME/f"root_{index:02d}_transport_02"
    if alternate.exists():
        unopened_transport_cost(index)
        return alternate
    return primary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    command = parser.add_mutually_exclusive_group(required=True)
    command.add_argument("--freeze", action="store_true")
    command.add_argument("--start-root", type=int, choices=range(1, ROOT_COUNT+1))
    command.add_argument("--recover-unopened-root", type=int, choices=range(1, ROOT_COUNT+1))
    args = parser.parse_args()
    if args.freeze:
        freeze()
    elif args.start_root is not None:
        start_root(args.start_root)
    else:
        start_root(args.recover_unopened_root, True)
