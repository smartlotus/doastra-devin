"""Explicit A02 counters; no success inference."""
from __future__ import annotations

from dataclasses import dataclass, asdict


@dataclass(slots=True)
class CounterLedger:
    query_count: int = 0
    shadow_query_count: int = 0
    control_count: int = 0
    continue_count: int = 0
    replace_count: int = 0
    forced_count: int = 0
    invalid_count: int = 0
    timeout_count: int = 0
    stop_request_count: int = 0

    def _increment(self, field: str) -> None:
        value = getattr(self, field)
        if value < 0:
            raise ValueError(f"counter {field} is negative")
        setattr(self, field, value + 1)

    def record_query(self, *, shadow: bool = False) -> None:
        self._increment("shadow_query_count" if shadow else "query_count")

    def record_control(self) -> None:
        self._increment("control_count")

    def record_adoption(self, *, replaced: bool, forced: bool = False) -> None:
        self._increment("replace_count" if replaced else "continue_count")
        if forced:
            self._increment("forced_count")

    def record_invalid(self) -> None:
        self._increment("invalid_count")

    def record_timeout(self) -> None:
        self._increment("timeout_count")

    def record_stop_request(self) -> None:
        self._increment("stop_request_count")

    def snapshot(self) -> dict[str, int]:
        return asdict(self)
