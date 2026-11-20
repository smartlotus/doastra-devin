"""Shared run-control for the deployment-efficiency package: authorization,
budget ledger, STOP handling, per-unit receipts and parent-status derivation.

A run directory holds one receipt per committed unit; the parent status is
always derived from receipts, never from a loop counter. A budget
interruption is recorded as BUDGET_EXHAUSTED and can never be read as
COMPLETE. Re-entering a run skips exactly the units whose receipts verify;
everything else recomputes.
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

AUTH_REQUIRED_FIELDS = ("schema", "execution_enabled", "authorized_by_user",
                        "authorized_actions", "protocol_digest", "cap_hours")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False,
                      separators=(",", ":"), allow_nan=False)


def sha256_text(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def unit_id(*parts):
    return sha256_text(canonical(list(parts)))


def check_authorization(auth, *, action, protocol_digest, run_root):
    """Every dispatch action requires a structured authorization object bound to
    this protocol's digest. Returns the remaining cap seconds."""
    if not isinstance(auth, dict):
        raise PermissionError("authorization must be a structured JSON object")
    missing = [f for f in AUTH_REQUIRED_FIELDS if f not in auth]
    if missing:
        raise PermissionError(f"authorization lacks required fields: {missing}")
    if auth["schema"] != "deployment-efficiency-authorization-v1":
        raise PermissionError(f"unexpected authorization schema {auth['schema']!r}")
    if auth["execution_enabled"] is not True:
        raise PermissionError("authorization.execution_enabled is not true")
    if not auth["authorized_by_user"]:
        raise PermissionError("authorization must record authorized_by_user")
    if action not in (auth["authorized_actions"] or []):
        raise PermissionError(f"action {action!r} is not in authorized_actions")
    if auth["protocol_digest"] != protocol_digest:
        raise PermissionError("authorization is bound to a different protocol digest")
    cap_hours = float(auth["cap_hours"])
    if cap_hours <= 0:
        raise PermissionError("authorization.cap_hours must be positive")
    if (Path(run_root) / "STOP").exists():
        raise PermissionError("STOP present in the run directory: dispatch refused")
    return cap_hours * 3600.0


class Budget:
    """Active-seconds ledger persisted inside the run; cap comes from the
    authorization, never from a wall-clock guess."""

    def __init__(self, run_root, cap_seconds, clock=time.perf_counter):
        self.run = Path(run_root)
        self.path = self.run / "budget_ledger.json"
        self.cap_seconds = cap_seconds
        self.clock = clock
        if self.path.is_file():
            state = read_json(self.path)
        else:
            state = {"spent_seconds": 0.0, "entries": []}
        self.state = state

    def remaining(self):
        return self.cap_seconds - self.state["spent_seconds"]

    def exhausted(self):
        return self.remaining() <= 0

    def charge(self, label, seconds):
        seconds = float(seconds)
        if seconds < 0:
            raise ValueError("budget charge must be non-negative")
        self.state["entries"].append(
            {"label": label, "seconds": seconds, "at": time.strftime("%Y-%m-%dT%H:%M:%SZ",
                                                                    time.gmtime())})
        self.state["spent_seconds"] += seconds
        self.save()

    def save(self):
        self.run.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.state, indent=2) + "\n", encoding="utf-8")


def commit_receipt(run_root, name, payload, expected_sha256s=None):
    """Atomic-ish unit receipt: temp write, digest check, rename. A receipt is
    the only proof a unit happened."""
    run = Path(run_root)
    receipts = run / "receipts"
    receipts.mkdir(parents=True, exist_ok=True)
    body = dict(payload)
    body["receipt_sha256"] = sha256_text(canonical(
        {k: v for k, v in body.items() if k != "receipt_sha256"}))
    target = receipts / f"{name}.json"
    tmp = receipts / f".partial_{name}.json"
    tmp.write_text(json.dumps(body, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    reread = read_json(tmp)
    if reread["receipt_sha256"] != body["receipt_sha256"]:
        tmp.unlink()
        raise IOError(f"receipt {name} failed its own digest check")
    tmp.replace(target)
    return target


def receipt(run_root, name):
    path = Path(run_root) / "receipts" / f"{name}.json"
    if not path.is_file():
        return None
    return read_json(path)


def valid_receipt(run_root, name):
    body = receipt(run_root, name)
    if not isinstance(body, dict) or "receipt_sha256" not in body:
        return None
    expected = body["receipt_sha256"]
    actual = sha256_text(canonical({k: v for k, v in body.items()
                                    if k != "receipt_sha256"}))
    if actual != expected:
        return None
    return body


def run_status(run_root, expected_units):
    """Derive parent status from child receipts only.

    - COMPLETE: every expected unit has a valid receipt
    - BUDGET_EXHAUSTED: a budget_ledger marked exhausted and units are missing
    - INCOMPLETE: units missing with budget left
    """
    run = Path(run_root)
    missing = [name for name in expected_units
               if valid_receipt(run_root, name) is None]
    budget_path = run / "budget_ledger.json"
    spent = read_json(budget_path)["spent_seconds"] if budget_path.is_file() else 0.0
    if not missing:
        return {"status": "COMPLETE", "missing_units": [], "spent_seconds": spent}
    if budget_path.is_file():
        cap = None
        auth = run / "authorization.json"
        if auth.is_file():
            cap = float(read_json(auth).get("cap_hours", 0)) * 3600.0
        if cap is not None and spent >= cap:
            return {"status": "BUDGET_EXHAUSTED", "missing_units": missing,
                    "spent_seconds": spent}
    return {"status": "INCOMPLETE", "missing_units": missing, "spent_seconds": spent}
