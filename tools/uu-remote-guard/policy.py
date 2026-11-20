"""Recovery decisions are separate from Windows side effects."""
from dataclasses import dataclass, field


@dataclass
class Policy:
    failure_seconds: int = 180
    cooldown_seconds: int = 600
    max_per_hour: int = 2
    max_per_day: int = 5


@dataclass
class State:
    bad_since: float | None = None
    attempts: list[float] = field(default_factory=list)
    last_seen: float | None = None


def decide(observation, state, now, policy, recovery_enabled=False):
    if state.last_seen is not None and (now < state.last_seen or now - state.last_seen > 90):
        state.bad_since = None
    state.last_seen = now
    state.attempts = [t for t in state.attempts if now - t < 86400]
    # Unknown IPC/session state must never be treated as an idle remote session.
    if observation.get("active_sessions", 0):
        state.bad_since = None
        return "ACTIVE_SESSION"
    if not observation.get("network_ok"):
        state.bad_since = None
        return "NETWORK_UNAVAILABLE"
    if observation.get("service") == "Running" and observation.get("ipc_ok"):
        state.bad_since = None
        return "LOCAL_READY_SESSION_LINK_UNVERIFIED"
    if state.bad_since is None or now < state.bad_since:
        state.bad_since = now
    if now - state.bad_since < policy.failure_seconds:
        return "CONFIRMING_FAILURE"
    if not recovery_enabled:
        return "RECOVERY_DISABLED"
    if observation.get("service") not in ("Running", "Stopped"):
        return "SERVICE_STATE_UNKNOWN_OR_TRANSITIONING"
    if not observation.get("identity_ok"):
        return "IDENTITY_UNVERIFIED"
    if len(state.attempts) >= policy.max_per_day:
        return "DAILY_CIRCUIT_OPEN"
    if sum(now - t < 3600 for t in state.attempts) >= policy.max_per_hour:
        return "HOURLY_CIRCUIT_OPEN"
    if state.attempts and now - max(state.attempts) < policy.cooldown_seconds:
        return "COOLDOWN"
    if observation.get("service") == "Stopped":
        return "START_SERVICE"
    # A failed UI IPC alone is not evidence that the host service is broken.
    if observation.get("server_present"):
        return "IPC_FAILED_HOST_STATE_UNKNOWN"
    if observation.get("session_query_ok") and observation.get("active_sessions") == 0:
        return "RESTART_SERVICE"
    return "HOST_STATE_UNKNOWN"
