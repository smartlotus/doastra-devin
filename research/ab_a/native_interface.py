"""Bounded native A02 controller qualification; engineering evidence only."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import sys
import time

import numpy as np

from .bank import PlanBank
from .interface import AdoptionAction, PlanSpec
from .ledger import CounterLedger
from .proposals import ObservationWindow, PolicyFrame, query_proposal


PAUSED = 75
BRANCH_CONTROLS = 27
CAP = 128 * 1024**2
SEEDS = (46005, 46010, 46020, 46025, 46030, 46001, 46011, 46016)


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def identity(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def array_sha(value):
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def commit(path, value):
    temporary = path.with_suffix(".part")
    with temporary.open("x", encoding="utf8") as stream:
        json.dump(value, stream, allow_nan=False, separators=(",", ":"))
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


class Budget:
    """Reserve before effects; unresolved operations are UNKNOWN and cannot replay."""

    def __init__(self, root, spec, resume):
        self.root, self.spec = root, spec
        self.path = root / "BUDGET.json"
        if resume:
            self.value = read(self.path)
            if (self.value["run_id"] != spec["run_id"] or self.value["binding"] != spec["binding"]
                    or self.value["pending"] is not None):
                raise ValueError("Foreign or UNKNOWN operations cannot resume")
        else:
            if self.path.exists():
                raise FileExistsError("Reconcile the existing budget")
            initial = spec["limits"]["initial_controls"]
            if type(initial) is not int or initial < 0:
                raise ValueError("The reconciled prior controls must remain charged")
            self.value = dict(run_id=spec["run_id"], binding=spec["binding"], pending=None,
                counts=dict(controls=initial, physics_steps=50*initial, resets=0, renders=0,
                            restores=0, active_queries=0, shadow_queries=0, optimizer_updates=0))
            commit(self.path, self.value)

    @property
    def counts(self):
        return self.value["counts"]

    def guard(self):
        if time.monotonic() >= self.spec["deadline_monotonic"]:
            raise TimeoutError("Cumulative A02 deadline exhausted")
        if (self.root / "STOP.json").exists():
            raise RuntimeError("Scoped STOP blocks further operations")
        if (Path("/kaggle/working") / "STOP").exists():
            raise RuntimeError("Global STOP blocks further operations")
        if shutil.disk_usage(self.root).free < self.spec.get("min_free_bytes", 12*1024**3):
            raise RuntimeError("Cloud free-space reserve exhausted")
        if sum(p.stat().st_size for p in self.root.rglob("*") if p.is_file()) >= CAP:
            raise RuntimeError("Evidence cap exhausted")

    def reserve(self, operation, **charges):
        self.guard()
        if self.value["pending"] is not None:
            raise ValueError("Unresolved previous operation")
        for key, amount in charges.items():
            limit_key = "updates" if key == "optimizer_updates" else key
            limit = self.spec["limits"].get(key, self.spec["limits"].get(limit_key))
            if type(amount) is not int or amount < 0 or limit is None or self.counts[key] + amount > limit:
                raise RuntimeError(f"Budget exhausted or invalid: {key}")
            if (key == "controls" and self.counts[key]+amount-self.spec["limits"]["initial_controls"]
                    > self.spec["limits"].get("new_controls", self.spec["limits"]["controls"])):
                raise RuntimeError("New-control allowance exhausted")
        for key, amount in charges.items():
            self.counts[key] += amount
        self.value["pending"] = operation
        commit(self.path, self.value)

    def completed(self):
        if self.value["pending"] is None:
            raise ValueError("No reserved operation to complete")
        self.value["pending"] = None
        commit(self.path, self.value)


def ambient():
    import torch
    state = np.random.get_state()
    return dict(python=random.getstate(), numpy=[state[0], state[1].tolist(), *state[2:]],
                torch=torch.get_rng_state().numpy().tobytes().hex())


def restore_ambient(value):
    import torch

    def tuples(item):
        return tuple(map(tuples, item)) if isinstance(item, (list, tuple)) else item

    random.setstate(tuples(value["python"]))
    state = value["numpy"]
    np.random.set_state((state[0], np.asarray(state[1], dtype=np.uint32), *state[2:]))
    torch.set_rng_state(torch.from_numpy(np.frombuffer(bytes.fromhex(value["torch"]), dtype=np.uint8).copy()))


def window(history, control):
    return ObservationWindow(PolicyFrame.capture(max(0, control-1), history[0]),
                             PolicyFrame.capture(control, history[1]))


@dataclass
class Controller:
    window: ObservationWindow
    bank: PlanBank
    active: str | None
    counters: CounterLedger
    policy_rng: np.random.Generator
    shadow_rng: np.random.Generator
    trace: list

    def packet(self):
        return dict(schema="ab-a-native-controller-v1", control=self.window.current.control,
            observation_sha256=self.window.observation_sha256, active=self.active,
            plans=[asdict(plan) for plan in self.bank._plans.values()], counters=self.counters.snapshot(),
            policy_rng=self.policy_rng.bit_generator.state, shadow_rng=self.shadow_rng.bit_generator.state,
            ambient=ambient(), trace=self.trace)


def controller_from(packet, history, control):
    if packet["schema"] != "ab-a-native-controller-v1" or packet["control"] != control:
        raise ValueError("Controller schema or control differs")
    observation = window(history, control)
    if observation.observation_sha256 != packet["observation_sha256"]:
        raise ValueError("Controller history differs from native restoration")
    bank = PlanBank()
    for value in packet["plans"]:
        bank.add(PlanSpec(**value))
    streams = [np.random.default_rng(), np.random.default_rng()]
    for stream, name in zip(streams, ("policy_rng", "shadow_rng"), strict=True):
        stream.bit_generator.state = packet[name]
    if packet["active"] is not None and bank.get(packet["active"]) is None:
        raise ValueError("Controller lost its active plan")
    restore_ambient(packet["ambient"])
    return Controller(observation, bank, packet["active"], CounterLedger(**packet["counters"]),
                      *streams, list(packet["trace"]))


def adoption_at(branch_control, period=8):
    return AdoptionAction.REPLACE if branch_control % period == 0 else AdoptionAction.CONTINUE


def pending_actions(state):
    active = state.bank.get(state.active)
    control = state.window.current.control
    if active is None or not active.legal_at(control):
        return np.empty((0, 2), dtype=np.float32)
    return np.asarray(active.actions[active.lane_at(control):], dtype=np.float32)


def propose(policy, state, budget, case, *, shadow=False):
    control = state.window.current.control
    operation = "shadow_queries" if shadow else "active_queries"
    budget.reserve(f"{operation}:case{case}:control{control}", **{operation: 1})
    feature = []

    def predict(history):
        embedding, actions = policy.chunk(history, return_feature=True)
        if np.asarray(embedding).shape != (266,) or not np.isfinite(embedding).all():
            raise ValueError("Nonfinite or wrong FTE conditioning")
        feature.append(array_sha(embedding))
        return actions

    rng = state.shadow_rng if shadow else state.policy_rng
    rng.integers(0, 2**63-1)
    before = identity(ambient())
    proposal = query_proposal(predict, state.window, state.counters, layout="fte6",
        source_id=f"fte{6101+case%2}", plan_id=f"case{case}_t{control}" + ("_shadow" if shadow else ""),
        available_at=control, shadow=shadow)
    if identity(ambient()) != before:
        raise ValueError("FTE query changed ambient RNG")
    lower, upper = np.asarray(budget.spec["action_bounds_m"])
    raw = np.asarray(proposal.plan.actions)
    if np.any(raw < lower) or np.any(raw > upper):
        state.counters.record_invalid()
        raise ValueError("CODE_NOT_QUALIFIED: proposed H6 outside physical action envelope")
    budget.completed()
    return proposal, feature[0]


def verify_terminal(terminated, info, env, success_predicate=None):
    # The diagnostic dyaw folds antipodal poses; native success uses raw yaw.
    actual = success_predicate(env) if success_predicate is not None else info["success"]
    if bool(terminated) != bool(actual):
        raise ValueError("Native terminal predicate differs")


def advance(env, mj, codec, policy, state, budget, case, copy_index, *, pause=False, success_predicate=None):
    while len(state.trace) < BRANCH_CONTROLS:
        budget.guard()
        branch_control = len(state.trace)
        control = env.current_step
        if control != state.window.current.control:
            raise ValueError("Controller and native clocks differ")
        before_input = state.window.observation_sha256
        proposal, feature = propose(policy, state, budget, case)
        state.bank.add(proposal.plan)
        if copy_index == 1:
            before_native = array_sha(codec.integration(env, mj))
            before_rng = identity(state.policy_rng.bit_generator.state)
            shadow, shadow_feature = propose(policy, state, budget, case, shadow=True)
            if (shadow.raw_actions != proposal.raw_actions or shadow_feature != feature
                    or before_native != array_sha(codec.integration(env, mj))
                    or before_input != state.window.observation_sha256
                    or before_rng != identity(state.policy_rng.bit_generator.state)):
                raise ValueError("Shadow query polluted active inference or native state")
        selection = state.bank.resolve(old_plan_id=state.active, new_plan_id=proposal.plan.plan_id,
            control=control, adoption=adoption_at(branch_control, budget.spec.get("adoption_period", 8)))
        state.active = selection.plan.plan_id
        state.counters.record_adoption(replaced=selection.plan.plan_id == proposal.plan.plan_id,
                                       forced=selection.reason == "FORCED_NO_LEGAL_OLD")
        action = np.asarray(selection.action, dtype=np.float32)
        budget.reserve(f"case{case}:copy{copy_index}:control{control}", controls=1, physics_steps=50, renders=1)
        observation, _, terminated, truncated, info = env.step(action)
        if env.current_step != control+1 or not np.array_equal(env.data.mocap_pos[env.mocap_id, :2].astype(np.float32), action):
            raise ValueError("Actual physical target or control clock differs from selected plan lane")
        verify_terminal(terminated, info, env, success_predicate)
        state.window = window([state.window.current.model_observation(), observation], env.current_step)
        state.counters.record_control()
        state.trace.append(dict(control=control, input_sha256=before_input, feature_sha256=feature,
            proposal=proposal.raw_actions, selected_plan=state.active, lane=selection.lane,
            reason=selection.reason, action=action.tolist(), observation_sha256=state.window.observation_sha256,
            integration_sha256=array_sha(codec.integration(env, mj)), success=bool(terminated),
            truncated=bool(truncated), dxy=float(info["dxy"]), dyaw=float(info["dyaw"])))
        budget.completed()
        if terminated or truncated:
            return False
        if pause and len(state.trace) == 13:
            return True
    return False


def save_native(codec, env, mj, state, budget, path):
    history = [state.window.previous.model_observation(), state.window.current.model_observation()]
    packet = codec.capture(env, mj, history, pending_actions(state), binding=budget.spec["binding"],
                           query_rng=state.policy_rng.bit_generator.state, counters=budget.counts.copy())
    used = sum(p.stat().st_size for p in budget.root.rglob("*") if p.is_file())
    return codec.save(path, packet, max_bytes=CAP-used-2*1024**2)


def restore_native(codec, env, mj, budget, path, checksum):
    budget.reserve(f"restore:{path.name}", restores=1, renders=1)
    result = codec.restore(env, mj, codec.load(path, checksum), binding=budget.spec["binding"])
    budget.completed()
    return result


def pause_on_request(codec, env, mj, state, budget, case):
    boundary = dict(run_id=budget.spec["run_id"], case=case, copy=1, branch_control=13, worker_pid=os.getpid())
    commit(budget.root / "PAUSE_READY.json", boundary)
    deadline = min(budget.spec["deadline_monotonic"], time.monotonic()+45)
    request_path = budget.root / "STOP.json"
    while not request_path.exists():
        if time.monotonic() >= deadline:
            raise TimeoutError("Scoped STOP request did not arrive")
        time.sleep(.25)
    request = read(request_path)
    if {key: request.get(key) for key in boundary} != boundary:
        raise ValueError("Foreign scoped STOP request")
    state.counters.record_stop_request()
    # STOP has been acknowledged. Native save is a bounded safe-point operation,
    # not a new scientific operation; no budget.guard() bypass is used to step.
    native_sha = save_native(codec, env, mj, state, budget, budget.root / "PAUSED_NATIVE.npz")
    controller = dict(state.packet(), run_id=budget.spec["run_id"], binding=budget.spec["binding"],
                      case=case, copy=1, counts=budget.counts.copy())
    commit(budget.root / "PAUSED_CONTROLLER.json", controller)
    controller_sha = sha(budget.root / "PAUSED_CONTROLLER.json")
    commit(budget.root / "PAUSED.json", dict(request=request, worker_pid=os.getpid(),
        checkpoint_sha256=native_sha, controller_sha256=controller_sha))
    return PAUSED


def make_cut(env, mj, codec, budget, root, case):
    budget.reserve(f"reset:case{case}", resets=1, renders=1)
    condition = root["condition"]
    if condition not in ("home", "target_x_m020"):
        raise ValueError("Unregistered engineering condition")
    env.target_xy = None if condition == "home" else env.sign_home_xy + np.asarray([-.02, 0.])
    observation, _ = env.reset(seed=root["reset_seed"])
    if not np.array_equal(env.model.body_pos[env.sign_body, :2],
                          env.sign_home_xy if condition == "home" else env.target_xy):
        raise ValueError("Frozen condition was not applied")
    first = PolicyFrame.capture(0, observation)
    ObservationWindow(first, first)
    budget.completed()
    budget.reserve(f"capture:case{case}", controls=1, physics_steps=50, renders=1)
    after, _, terminated, truncated, _ = env.step(np.asarray(budget.spec["capture_xy_m"], dtype=np.float32))
    if terminated or truncated:
        raise ValueError("Registered capture became terminal before the qualification cut")
    budget.completed()
    state = Controller(window([observation, after], 1), PlanBank(), None, CounterLedger(),
        np.random.default_rng(budget.spec["active_rng_seed"]+case),
        np.random.default_rng(budget.spec["shadow_rng_seed"]+case), [])
    path = budget.root / f"CASE_{case}_CUT.npz"
    checksum = save_native(codec, env, mj, state, budget, path)
    controller = state.packet()
    commit(budget.root / f"CASE_{case}_CUT.json", dict(controller=controller, sha256=checksum))
    return path, checksum, controller


def run(spec, evidence, phase, env_cls, mj, codec, policies, success_predicate=None):
    resume = phase == "resume"
    budget = Budget(evidence, spec, resume)
    if len(spec["roots"]) != 8 or tuple(root["reset_seed"] for root in spec["roots"]) != SEEDS:
        raise ValueError("Frozen eight-root identity differs")
    results = []
    for case, root in enumerate(spec["roots"]):
        budget.guard()
        policy = policies[6101+case%2]
        env = env_cls(spec["scene"], max_steps=1000)
        try:
            if env.model.opt.timestep != .002:
                raise ValueError("Native physics substep changed")
            cut = evidence / f"CASE_{case}_CUT.npz"
            if resume and case == 0:
                cut_info = read(evidence / "CASE_0_CUT.json")
            else:
                cut, checksum, controller = make_cut(env, mj, codec, budget, root, case)
                cut_info = dict(sha256=checksum, controller=controller)
            rows = []
            for copy_index in range(2):
                if resume and case == 0 and copy_index == 0:
                    rows.append(read(evidence / "CASE_0_COPY_0.json"))
                    continue
                if resume and case == 0:
                    paused = read(evidence / "PAUSED.json")
                    if paused["worker_pid"] == os.getpid() or read(evidence / "STOP_CONSUMED.json") != paused["request"]:
                        raise ValueError("Resume lacks a consumed STOP from a different worker")
                    if sha(evidence / "PAUSED_CONTROLLER.json") != paused["controller_sha256"]:
                        raise ValueError("Paused controller bytes changed")
                    saved = read(evidence / "PAUSED_CONTROLLER.json")
                    if (saved["run_id"] != spec["run_id"] or saved["binding"] != spec["binding"]
                            or saved["counts"] != budget.counts or saved["case"] != case or saved["copy"] != copy_index):
                        raise ValueError("Paused controller binding or cumulative counters differ")
                    history, pending, meta = restore_native(codec, env, mj, budget,
                        evidence / "PAUSED_NATIVE.npz", paused["checkpoint_sha256"])
                    if meta["counters"] != saved["counts"]:
                        raise ValueError("Native and controller cumulative counters differ")
                    state = controller_from(saved, history, env.current_step)
                    if len(state.trace) != 13 or not np.array_equal(pending, pending_actions(state)) or not len(pending):
                        raise ValueError("Partial action queue or trace cursor differs after STOP")
                else:
                    history, pending, _ = restore_native(codec, env, mj, budget, cut, cut_info["sha256"])
                    state = controller_from(cut_info["controller"], history, env.current_step)
                    if len(pending):
                        raise ValueError("Initial cut unexpectedly contains a pending plan")
                needs_pause = advance(env, mj, codec, policy, state, budget, case, copy_index,
                    pause=not resume and case == 0 and copy_index == 1, success_predicate=success_predicate)
                if needs_pause:
                    return pause_on_request(codec, env, mj, state, budget, case)
                row = dict(trace=state.trace, controller_counters=state.counters.snapshot(),
                           trace_sha256=identity(state.trace))
                commit(evidence / f"CASE_{case}_COPY_{copy_index}.json", row)
                rows.append(read(evidence / f"CASE_{case}_COPY_{copy_index}.json"))
            if rows[0]["trace"] != rows[1]["trace"]:
                raise ValueError(f"CODE_NOT_QUALIFIED: paired native traces differ for case {case}")
            if not rows[0]["trace"]:
                raise ValueError("Qualification produced no compared controls")
            controls = len(rows[0]["trace"])
            for row in rows:
                counter = row["controller_counters"]
                if (counter["control_count"] != controls
                        or counter["continue_count"]+counter["replace_count"] != controls
                        or counter["invalid_count"] or counter["timeout_count"]):
                    raise ValueError("Branch controller action counters do not reconcile")
            if (rows[0]["controller_counters"]["query_count"] != controls
                    or rows[1]["controller_counters"]["query_count"] != controls
                    or rows[0]["controller_counters"]["shadow_query_count"] != 0
                    or rows[1]["controller_counters"]["shadow_query_count"] != controls):
                raise ValueError("Branch controller query counters do not reconcile")
            if case == 0 and not (evidence / "STOP_CONSUMED.json").exists():
                raise ValueError("Early termination prevented the required STOP qualification")
            results.append(dict(case=case, seed=root["reset_seed"], condition=root["condition"],
                fte_seed=6101+case%2, compared_controls=controls, trace_sha256=rows[0]["trace_sha256"],
                baseline_trace_sha256=rows[0]["trace_sha256"], shadow_trace_sha256=rows[1]["trace_sha256"],
                cut_sha256=cut_info["sha256"], paired_equal=True, external_stop_resume=case == 0,
                terminal=rows[0]["trace"][-1]["success"] or rows[0]["trace"][-1]["truncated"]))
        finally:
            env.close()
    compared = sum(row["compared_controls"] for row in results)
    total_controls = spec["limits"]["initial_controls"]+8+2*compared
    expected = dict(controls=total_controls, physics_steps=50*total_controls, resets=8,
                    renders=8+8+2*compared+17, restores=17, active_queries=2*compared,
                    shadow_queries=compared, optimizer_updates=0)
    if budget.counts != expected or budget.value["pending"] is not None or len(results) != 8:
        raise ValueError("Final cumulative cost does not reconcile")
    commit(evidence / "MATRIX.json", dict(status="A02_NATIVE_INTERFACE_PASS_ENGINEERING_ONLY",
        run_id=spec["run_id"], binding=spec["binding"], counts=budget.counts, cases=results,
        stop_resume=True, optimizer_updates=0, a03_open=False))
    return 0


def main():
    if len(sys.argv) != 4 or sys.argv[3] not in ("start", "resume"):
        raise ValueError("Expected spec.json evidence start|resume")
    spec_path, evidence, phase = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
    spec = read(spec_path)
    import torch
    import mujoco
    from _shared import native_state as codec
    from _shared.native_policy import FTE6
    if mujoco.__version__ != "3.3.7" or os.environ.get("MUJOCO_GL") != "egl":
        raise ValueError("Frozen native runtime differs")
    if sha(Path(mujoco.__file__).parent / "libmujoco.so.3.3.7") != spec["runtime"]["mujoco_library_sha256"]:
        raise ValueError("Native MuJoCo library bytes differ")
    if sha(Path(spec["env_source"]) / "env_gym_ee.py") != spec["runtime"]["native_paths"]["env"]["sha256"]:
        raise ValueError("Native environment source bytes differ")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    sys.path.insert(0, spec["env_source"])
    from env_gym_ee import PushT
    from helper import check_xy_pose_match

    def success_predicate(env):
        return check_xy_pose_match(env.model, env.data, "T_sign_anchor", "T_block_anchor",
                                   pos_tol=.015, yaw_tol_deg=5)[0]
    try:
        policies = {seed: FTE6(spec["processors"], spec["heads"], spec["processor_pins"],
                              spec["head_pins"], seed, "cpu") for seed in (6101, 6102)}
        return run(spec, evidence, phase, PushT, mujoco, codec, policies, success_predicate)
    except Exception as error:
        commit(evidence / "WORKER_FAILURE.json", dict(status="CODE_NOT_QUALIFIED", stage=phase,
            error_type=type(error).__name__, error=str(error)[:2000], automatic_replay=False, a03_open=False))
        raise


if __name__ == "__main__":
    raise SystemExit(main())
