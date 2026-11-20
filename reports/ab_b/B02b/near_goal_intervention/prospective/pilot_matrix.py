"""Coordinate the eight paired episodes for one sealed physical root."""
from collections import Counter
from functools import partial
from hashlib import file_digest
from pathlib import Path

from .pilot_episode import episode
from .pilot_policies import ARMS, intervention_step
from .qualification import commit


SEEDS = (954111001, 954111002)
FEASIBILITY_SEEDS = range(2068111800, 2068111808)
PLAN = tuple((seed, arm) for seed in SEEDS for arm in ARMS)
LIMITS = dict(resets=8, controls=8000, physics_steps=400000, fte_queries=1342,
              native_policy_queries=1342, teacher_queries=0, teacher_nfe=0, optimizer_updates=0)


def is_digest(value):
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def validate_root(root):
    seed = root["reset_seed"]
    if type(seed) is not int or seed not in FEASIBILITY_SEEDS or root["cohort"] != "feasibility":
        raise ValueError("Only the eight registered feasibility roots can enter this worker")
    if root["id"] != f"feasibility-{seed-FEASIBILITY_SEEDS.start+1:03d}":
        raise ValueError("Registered feasibility root identity differs")
    if not all(is_digest(root[k]) for k in ("physical_reset_sha256", "native_vector_sha256")):
        raise ValueError("Both reset identity encodings are required")


def bound_output(path, aid):
    if not path.is_file() or path.stat().st_size != aid["bytes"]:
        raise ValueError("Returned episode trace size differs")
    with path.open("rb") as content:
        if file_digest(content, "sha256").hexdigest() != aid["sha256"]:
            raise ValueError("Returned episode trace bytes differ")


def run_one_root(env, mj, pose_match, ledger, root, heads):
    """Use normal native ledger and episode interfaces; preserve all eight intended rows."""
    validate_root(root)
    if tuple(sorted(heads)) != SEEDS or len({id(model) for model in heads.values()}) != 2:
        raise ValueError("Both independent frozen recovery heads are required")
    if ledger.limits != LIMITS or any(ledger.counts.values()) or ledger.pending is not None:
        raise ValueError("Root requires a fresh exact fixed-cap ledger")
    result = dict(status="STARTED", contract_id=ledger.spec["contract_id"], root=root,
                  registered_cells=[dict(seed=seed, arm=arm, assigned_step=intervention_step(arm, root["reset_seed"]))
                                    for seed, arm in PLAN],
                  rows=[], missing=[], counts=dict(ledger.counts), pending=None, automatic_replay=False)
    output = Path(ledger.output)
    path = output / "PILOT_ROOT_RESULT.json"
    if path.exists():
        raise FileExistsError("Reconcile the original root attempt")
    commit(path, result)
    evaluate = partial(episode, env, mj, pose_match, ledger, root)
    image = None
    error_type = None
    for seed, arm in PLAN:
        sibling, = (other for other in SEEDS if other != seed)
        before = Counter(ledger.counts)
        try:
            ledger.guard()
            row = evaluate(arm, seed, heads[seed], heads[sibling], expected_image_sha=image)
            charges = {key: ledger.counts[key] - before[key] for key in before}
            if (row["root"], row["seed"], row["arm"], row["charges"], row["pending"]) != (
                    root["id"], seed, arm, charges, ledger.pending):
                raise ValueError("Returned row does not belong to the registered episode")
            bound_output(output / f"{root['id']}_{seed}_{arm}_TRACE.jsonl", row["trace"])
            result["rows"].append(row)
            if row["status"] == "TECHNICAL_UNKNOWN":
                error_type = row["technical_error"]
                break
            if row["status"] not in ("SUCCESS", "TIMEOUT", "ACTION_OUT_OF_ENVELOPE"):
                raise ValueError("Unregistered episode terminal state")
            start = row["initial_observation_sha256"]
            if not is_digest(start) or (image is not None and start != image):
                raise ValueError("The eight episodes must start from the same raw observation")
            image = start
            result.update(counts=dict(ledger.counts), pending=ledger.pending)
            commit(path, result)
        except (OSError, RuntimeError, ValueError) as error:
            error_type = type(error).__name__
            break
    present = {(row["seed"], row["arm"]) for row in result["rows"]}
    result["missing"] = [dict(seed=seed, arm=arm, disposition="UNSTARTED_AFTER_TECHNICAL_STOP")
                         for seed, arm in PLAN if (seed, arm) not in present]
    names = ("SUCCESS", "TIMEOUT")
    complete = all(row["status"] in names for row in result["rows"]) and len(result["rows"]) == 8
    result.update(status="COMPLETE" if complete and error_type is None else "INCOMPLETE",
                  error_type=error_type, counts=dict(ledger.counts), pending=ledger.pending)
    commit(path, result)
    return result
