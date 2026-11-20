"""Versioned training-budget contracts and durable elapsed-time accounting."""
from contextlib import contextmanager
import math
import time


BUDGET_CONTRACT_VERSION = 2
DEFAULT_INITIALIZATION_RESERVE_SECONDS = 15.0
DEFAULT_STEP_ADMISSION_RESERVE_SECONDS = 20.0
DEFAULT_FINALIZATION_RESERVE_SECONDS = 10.0


def _finite_nonnegative(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
        raise ValueError(f"Invalid {name}")
    return float(value)


def budget_contract(spec):
    """Return the explicit v2 contract represented by a TrainSpec mapping."""
    if hasattr(spec, "__dataclass_fields__"):
        spec = {name: getattr(spec, name) for name in spec.__dataclass_fields__}
    if not isinstance(spec, dict):
        raise ValueError("Training budget spec must be a mapping")
    version = spec.get("budget_contract_version")
    if type(version) is not int or version != BUDGET_CONTRACT_VERSION:
        raise ValueError("Unsupported or missing training budget contract version")
    cap = spec.get("max_seconds")
    if type(cap) is not int or cap < 1:
        raise ValueError("Invalid training active-time cap")
    init_reserve = _finite_nonnegative(spec.get("initialization_reserve_seconds"), "initialization reserve")
    step_reserve = _finite_nonnegative(spec.get("step_admission_reserve_seconds"), "step-admission reserve")
    final_reserve = _finite_nonnegative(spec.get("finalization_reserve_seconds"), "finalization reserve")
    return {
        "schema_version": "training-budget-contract-v2",
        "version": BUDGET_CONTRACT_VERSION,
        "max_active_seconds": cap,
        "active_clock": "monotonic_per_worker_session",
        "active_scope": (
            "from after input verification, resource preflight and run manifest freeze through model setup, "
            "initial validation, updates, periodic/final checkpointing and optional final validation; "
            "excludes pre-manifest preparation and true pause waits"
        ),
        "wall_clock": "utc_epoch_from_first_worker_process_creation_including_preparation_and_pauses",
        "report_cutoff": "active_seconds is frozen after computation/final-validation stages and before terminal report persistence",
        "initialization_reserve_seconds": init_reserve,
        "step_admission_reserve_seconds": step_reserve,
        "finalization_reserve_seconds": final_reserve,
        "update_admission_rule": "remaining_active_seconds must be strictly greater than step_admission plus finalization reserves",
        "resume_admission_rule": "remaining_active_seconds must be strictly greater than initialization plus finalization reserves",
        "overrun_rule": "record actual overrun and set BUDGET_OVERRUN; never truncate elapsed or mark budget compliant",
        "pause_rule": "accumulate per-process monotonic active segments; exclude time between clean PAUSED and resumed sessions",
        "stage_timing_rule": "host-observed stage aggregates at existing synchronization points and progress/checkpoint boundaries; no added per-update CUDA synchronization",
    }


def validate_budget_contract(contract, expected=None):
    if not isinstance(contract, dict) or contract.get("schema_version") != "training-budget-contract-v2" or contract.get("version") != 2:
        raise ValueError("Unknown or incomplete training budget contract")
    required = {
        "max_active_seconds", "active_clock", "active_scope", "wall_clock", "report_cutoff",
        "initialization_reserve_seconds", "step_admission_reserve_seconds", "finalization_reserve_seconds",
        "update_admission_rule", "resume_admission_rule", "overrun_rule", "pause_rule", "stage_timing_rule",
    }
    if not required.issubset(contract):
        raise ValueError("Training budget contract is missing required fields")
    cap = contract["max_active_seconds"]
    if type(cap) is not int or cap < 1:
        raise ValueError("Invalid training active-time cap")
    init_reserve = _finite_nonnegative(contract["initialization_reserve_seconds"], "initialization reserve")
    step_reserve = _finite_nonnegative(contract["step_admission_reserve_seconds"], "step-admission reserve")
    final_reserve = _finite_nonnegative(contract["finalization_reserve_seconds"], "finalization reserve")
    if expected is not None and contract != expected:
        raise ValueError("Training budget contract drift")
    return contract


class BudgetSession:
    """Injectable monotonic timer with aggregate stage accounting."""

    def __init__(self, contract, *, prior_active_seconds=0.0, run_started_at_epoch=None,
                 stage_seconds=None, monotonic_clock=None, wall_clock=None):
        self.contract = validate_budget_contract(contract)
        self.cap = float(contract["max_active_seconds"])
        self.initialization_reserve = float(contract["initialization_reserve_seconds"])
        self.step_reserve = float(contract["step_admission_reserve_seconds"])
        self.finalization_reserve = float(contract["finalization_reserve_seconds"])
        self.prior = _finite_nonnegative(prior_active_seconds, "prior active time")
        self._clock = monotonic_clock or time.monotonic
        self._wall = wall_clock or time.time
        self._started = self._clock()
        origin = self._wall() if run_started_at_epoch is None else run_started_at_epoch
        self.run_started_at_epoch = _finite_nonnegative(origin, "run wall-clock origin")
        self.stage_seconds = dict(stage_seconds or {})
        self._frozen_elapsed = None
        for name, seconds in self.stage_seconds.items():
            if not isinstance(name, str) or not name:
                raise ValueError("Invalid stage name")
            self.stage_seconds[name] = _finite_nonnegative(seconds, f"stage {name}")

    def elapsed(self):
        if self._frozen_elapsed is not None:
            return self._frozen_elapsed
        delta = self._clock() - self._started
        if not math.isfinite(delta) or delta < 0:
            raise ValueError("Monotonic clock moved backwards or returned a nonfinite value")
        return self.prior + delta

    def raise_elapsed_floor(self, seconds, *, stage="unattributed_checkpoint_elapsed"):
        seconds = _finite_nonnegative(seconds, "checkpoint elapsed")
        current = self.elapsed()
        if seconds > current:
            delta = seconds - current
            self.prior += delta
            self.record_stage(stage, delta)

    def freeze(self):
        if self._frozen_elapsed is None:
            self._frozen_elapsed = self.elapsed()
        return self._frozen_elapsed

    def remaining(self):
        return self.cap - self.elapsed()

    def can_initialize(self):
        return self.remaining() > self.initialization_reserve + self.finalization_reserve

    def can_start_update(self):
        return self.remaining() > self.step_reserve + self.finalization_reserve

    def can_start_validation(self):
        return self.remaining() > self.finalization_reserve

    def can_start_checkpoint(self):
        return self.remaining() > 0

    def record_stage(self, name, seconds):
        if not isinstance(name, str) or not name:
            raise ValueError("Invalid stage name")
        self.stage_seconds[name] = self.stage_seconds.get(name, 0.0) + _finite_nonnegative(seconds, f"stage {name}")

    @contextmanager
    def measure(self, name):
        started = self._clock()
        try:
            yield
        finally:
            duration = self._clock() - started
            self.record_stage(name, duration)

    def snapshot(self, *, status, updated_at_epoch=None, wall_seconds=None):
        elapsed = self.elapsed()
        now = _finite_nonnegative(self._wall() if updated_at_epoch is None else updated_at_epoch,
                                  "snapshot wall-clock time")
        wall = max(0.0, now - self.run_started_at_epoch) if wall_seconds is None else _finite_nonnegative(wall_seconds, "wall time")
        accounted = sum(value for name, value in self.stage_seconds.items()
                        if name != "terminal_artifact_flush_outside_active_cutoff")
        if accounted > elapsed + 1e-6:
            raise ValueError("Training stage ledger exceeds the active-time total")
        return {
            "schema_version": "training-budget-ledger-v2",
            "budget_contract_version": BUDGET_CONTRACT_VERSION,
            "budget_contract": self.contract,
            "run_started_at_epoch": self.run_started_at_epoch,
            "active_total_seconds": elapsed,
            "wall_seconds": wall,
            "wall_clock_regressed": now < self.run_started_at_epoch,
            "stage_seconds": dict(sorted(self.stage_seconds.items())),
            "accounted_active_stage_seconds": accounted,
            "unattributed_active_seconds": max(0.0, elapsed - accounted),
            "status": status,
            "updated_at_epoch": now,
        }


def recover_budget_state(ledger, contract, *, durable_active_seconds, progress=None, now_epoch=None):
    """Validate a paused/interrupted v2 ledger and return a conservative resume base."""
    validate_budget_contract(contract)
    if not isinstance(ledger, dict) or ledger.get("schema_version") != "training-budget-ledger-v2":
        raise ValueError("Missing or unsupported durable training budget ledger")
    validate_budget_contract(ledger.get("budget_contract"), expected=contract)
    if ledger.get("budget_contract_version") != 2:
        raise ValueError("Training budget ledger version mismatch")
    stored = _finite_nonnegative(ledger.get("active_total_seconds"), "ledger active time")
    accounted = _finite_nonnegative(ledger.get("accounted_active_stage_seconds"), "accounted stage time")
    unattributed = _finite_nonnegative(ledger.get("unattributed_active_seconds"), "unattributed active time")
    if not math.isclose(accounted + unattributed, stored, rel_tol=0, abs_tol=1e-6):
        raise ValueError("Training stage ledger does not reconcile with active time")
    durable = _finite_nonnegative(durable_active_seconds, "durable active time")
    run_started = _finite_nonnegative(ledger.get("run_started_at_epoch"), "run wall-clock origin")
    stages = ledger.get("stage_seconds")
    if not isinstance(stages, dict):
        raise ValueError("Training budget ledger is missing stage totals")
    clean_stages = {name: _finite_nonnegative(value, f"stage {name}") for name, value in stages.items()}
    status = ledger.get("status")
    if status in ("COMPLETE", "BUDGET_EXHAUSTED", "BUDGET_OVERRUN"):
        raise ValueError(f"Training run is terminal ({status}); it cannot be resumed")
    if status not in ("PAUSED", "RUNNING"):
        raise ValueError(f"Training run status is not resumable ({status})")
    now = _finite_nonnegative(time.time() if now_epoch is None else now_epoch,
                              "recovery wall-clock value")
    recovered_gap = 0.0
    if status == "RUNNING":
        anchors = [ledger.get("updated_at_epoch", run_started)]
        if isinstance(progress, dict) and progress.get("status") in ("RUNNING", "LOADING"):
            anchors.append(progress.get("updated_at", run_started))
        valid_anchors = [float(a) for a in anchors if isinstance(a, (int, float)) and not isinstance(a, bool) and math.isfinite(a)]
        recovered_gap = max(0.0, now - max(valid_anchors, default=float(run_started)))
    total = max(stored, durable) + recovered_gap
    reconciled = max(0.0, durable - stored) + recovered_gap
    if reconciled:
        clean_stages["unattributed_recovery_upper_bound"] = clean_stages.get("unattributed_recovery_upper_bound", 0.0) + reconciled
    sessions = ledger.get("sessions")
    if not isinstance(sessions, list) or any(not isinstance(row, dict) for row in sessions):
        raise ValueError("Training budget ledger is missing session history")
    sessions = [dict(row) for row in sessions]
    events = ledger.get("budget_events")
    if not isinstance(events, list) or any(not isinstance(row, dict) for row in events):
        raise ValueError("Training budget ledger is missing valid budget events")
    if status == "RUNNING" and sessions:
        sessions[-1]["status"] = "INTERRUPTED_RECOVERED_WITH_UPPER_BOUND"
        sessions[-1]["recovery_gap_upper_bound_seconds"] = recovered_gap
        sessions[-1]["ended_at_epoch"] = now
    return {
        "prior_active_seconds": total,
        "run_started_at_epoch": float(run_started),
        "stage_seconds": clean_stages,
        "sessions": sessions,
        "budget_events": [dict(row) for row in events],
        "recovery_gap_upper_bound_seconds": recovered_gap,
        "reconciled_durable_elapsed_seconds": reconciled,
    }
