"""Read a coordination snapshot and suggest follow-up; never send or own work."""
import argparse
import copy
import hashlib
import json
import math
from pathlib import Path
import time

STATES = {"READY", "SENT", "ACCEPTED", "WORKING", "DELIVERED", "CONSUMED",
          "BLOCKED_EXTERNAL", "PAUSED_BY_USER", "UNKNOWN", "CLOSED"}
TERMINAL = {"CLOSED", "CONSUMED", "PAUSED_BY_USER"}
V2_FIELDS = ("task_id", "revision", "input_identity", "owner", "next_action",
             "next_checkpoint", "resume_trigger", "blocked_reason")
ACCEPT_REVIEW_SECONDS = 15 * 60
REMINDER_SECONDS = 30 * 60
ESCALATE_SECONDS = 60 * 60


def classify_send_result(reply):
    """Classify tool transport evidence, never infer receiver acknowledgement."""
    if not isinstance(reply, dict):
        return {"send_outcome": "UNKNOWN", "receiver_acknowledged": False}
    blocks = reply.get("content", [])
    if not isinstance(blocks, list):
        blocks = []
    texts = [item["text"] for item in blocks if isinstance(item, dict)
             and item.get("type") == "text" and isinstance(item.get("text"), str)]
    no_turn = any("Cannot steer" in value and "active turn id" in value
                  for value in texts)
    if reply.get("isError") is True or no_turn:
        return {"send_outcome": "FAILED_TRANSPORT",
                "error_code": "NO_ACTIVE_TURN" if no_turn else "TOOL_ERROR",
                "receiver_acknowledged": False}
    for value in texts:
        try:
            payload = json.loads(value)
        except (TypeError, ValueError):
            continue
        if isinstance(payload, dict) and payload.get("threadId"):
            return {"send_outcome": "ACCEPTED_NOT_ACK",
                    "receiver_acknowledged": False}
    return {"send_outcome": "UNKNOWN", "receiver_acknowledged": False}


def epoch(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite epoch")
    return float(value)


def binding(row):
    """Legacy IDs retain their keys; new records bind revision and input explicitly."""
    if row.get("record_version", 1) == 1:
        return row["handoff_id"]
    return [row["handoff_id"], row["task_id"], row["revision"],
            row["input_identity"], row["owner"]]


def validate(row):
    if not isinstance(row, dict):
        raise ValueError("handoff must be an object")
    if not isinstance(row.get("handoff_id"), str) or not row["handoff_id"]:
        raise ValueError("Missing handoff_id")
    if row.get("state") not in STATES:
        raise ValueError("Unknown handoff state")
    if type(row.get("record_version", 1)) is not int or row.get("record_version", 1) not in (1, 2):
        raise ValueError("Unsupported record_version")
    if row.get("send_outcome") not in {None, "NOT_ATTEMPTED", "ACCEPTED_NOT_ACK", "FAILED_TRANSPORT", "UNKNOWN"}:
        raise ValueError("Unknown send_outcome")
    if row.get("record_version") == 2:
        missing = [name for name in V2_FIELDS if name not in row]
        if missing:
            raise ValueError("Missing v2 fields: " + ", ".join(missing))
        for name in ("task_id", "revision", "input_identity", "owner", "next_action", "resume_trigger"):
            if not isinstance(row[name], str) or not row[name].strip():
                raise ValueError(name + " must be a nonempty string")
        if not isinstance(row["blocked_reason"], str):
            raise ValueError("blocked_reason must be a string")
        if row["state"] == "BLOCKED_EXTERNAL" and not row["blocked_reason"].strip():
            raise ValueError("External block requires blocked_reason")
        if row["next_checkpoint"] is not None:
            epoch(row["next_checkpoint"], "next_checkpoint")
    for name in ("consumed_delivery_keys", "consumed_recovery_keys", "progress_identities", "depends_on"):
        values = row.get(name, [])
        if not isinstance(values, list) or any(not isinstance(v, str) or not v for v in values):
            raise ValueError(name + " must be a list of nonempty strings")
    for name in ("observation", "artifact", "durable_delivery", "event_receipts"):
        if not isinstance(row.get(name, {}), dict):
            raise ValueError(name + " must be an object")
    return row


def evaluate(row, now):
    """Observation flags must come from evidence, not inferred chat activity."""
    now = epoch(now, "now")
    validate(row)
    identity = row["handoff_id"]
    state = row["state"]
    sent = epoch(row.get("sent_at", row.get("created_at")), "sent_at/created_at")
    observed = row.get("observation", {})
    if row.get("record_version") == 2 and observed:
        if observed.get("binding") != binding(row):
            raise ValueError("Observation does not match current task/revision/input/owner")
    for name in ("worker_running", "delivery_verified"):
        if observed.get(name) is not None and not isinstance(observed[name], bool):
            raise ValueError(name + " must be boolean or null")
    progress = max(epoch(observed.get("last_progress_at", sent), "observation.last_progress_at"),
                   epoch(row.get("last_progress_at", sent), "last_progress_at"))
    checked = row.get("checked_at")
    reminder = row.get("reminded_at")
    escalated = row.get("escalated_at")
    if checked is not None:
        checked = epoch(checked, "checked_at")
    if reminder is not None:
        reminder = epoch(reminder, "reminded_at")
    if escalated is not None:
        escalated = epoch(escalated, "escalated_at")
    future = any(value > now for value in (sent, progress, checked, reminder, escalated) if value is not None)

    def result(action, reason, evidence=""):
        stable = action in {"DELIVER_AND_CONTINUE", "RECOVER_RECEIVER_FROM_DURABLE_HANDOFF"}
        key_source = [binding(row), action, evidence] if stable else [binding(row), action, progress, evidence]
        key = hashlib.sha256(json.dumps(key_source, separators=(",", ":")).encode()).hexdigest()
        duplicate = (key == row.get("last_action_key") and not (
            row.get("record_version") == 2 and stable)) or (
            action == "DELIVER_AND_CONTINUE" and key in row.get("consumed_delivery_keys", [])) or (
            action == "RECOVER_RECEIVER_FROM_DURABLE_HANDOFF" and key in row.get("consumed_recovery_keys", []))
        return {"handoff_id": identity, "action": "NO_ACTION" if duplicate else action,
                "reason": "Already handled this evidence/state" if duplicate else reason,
                "action_key": key, "delivery_key": key if action == "DELIVER_AND_CONTINUE" else None,
                "recovery_key": key if action == "RECOVER_RECEIVER_FROM_DURABLE_HANDOFF" else None,
                "receiver": row.get("receiver"),
                "sender": row.get("sender"), "automatic_reassignment": False,
                "external_actions_performed": False}

    def inspect(action, reason):
        if checked is not None and checked >= progress and now - checked < ACCEPT_REVIEW_SECONDS:
            return result("NO_ACTION", "Recent inspection; wait for next review or actual evidence")
        return result(action, reason, "inspection_window:" + str(int(now // ACCEPT_REVIEW_SECONDS)))

    if state in TERMINAL:
        return result("NO_ACTION", "Closed or user-paused handoff; do not reopen")
    if future:
        return result("CHECK_CLOCK", "Future timestamp; no reminder or ownership inference")
    if state == "UNKNOWN":
        return inspect("RECONCILE_UNKNOWN", "Unknown task outcome; reconcile original evidence, never replay")
    # Actual usable artifacts take precedence over the outcome of a notification.
    if observed.get("delivery_verified") is True:
        evidence = observed.get("delivery_evidence")
        if not isinstance(evidence, str) or not evidence:
            raise ValueError("Verified delivery needs a precise evidence reference")
        delivered = result("DELIVER_AND_CONTINUE", "Verified artifact arrived; no chat ACK needed", evidence)
        if delivered["action"] == "NO_ACTION":
            return delivered
        artifact = row.get("artifact", {})
        expiry = observed.get("delivery_expires_at", artifact.get("expiry_epoch", artifact.get("access_expiry_epoch")))
        if expiry is not None and now >= epoch(expiry, "delivery_expires_at"):
            return inspect("REFRESH_DELIVERY_INPUT", "Delivered input expired; obtain a new bound input, no launch")
        return delivered
    if state == "BLOCKED_EXTERNAL":
        return result("WAIT_EXTERNAL_EVENT", "Missing real external input; do not wake repeatedly")
    review_after = row.get("review_after", row.get("next_checkpoint"))
    if review_after is not None and now < epoch(review_after, "review_after"):
        return result("NO_ACTION", "Within the recorded next review point")
    if row.get("send_outcome") == "FAILED_TRANSPORT":
        if observed.get("worker_running") is True:
            return inspect("INSPECT_EXISTING_WORKER",
                           "Transport failed but worker exists; inspect, never relaunch")
        fallback = row.get("durable_delivery", {})
        path = fallback.get("path")
        digest = fallback.get("sha256")
        verified = (fallback.get("verified") is True and isinstance(path, str) and path
                    and isinstance(digest, str) and len(digest) == 64
                    and all(c in "0123456789abcdef" for c in digest.lower()))
        if row.get("record_version") == 2:
            verified = verified and fallback.get("binding") == binding(row)
        if not verified:
            return result("PERSIST_FAILED_DELIVERY",
                          "Transport failed; save exact handoff in existing owner queue, not SENT")
        if checked is not None and checked >= progress and now - checked < ACCEPT_REVIEW_SECONDS:
            return result("NO_ACTION", "Recent inspection; wait for next review or actual evidence")
        return result("RECOVER_RECEIVER_FROM_DURABLE_HANDOFF",
                      "Use verified file and supported receiver wakeup; no blind resend or writer takeover",
                      json.dumps([path, digest.lower()]))
    if row.get("send_outcome") == "UNKNOWN":
        return inspect("VERIFY_MESSAGE_DELIVERY", "Sending outcome unknown; inspect before resending")
    age = now - progress
    if observed.get("worker_running") is True:
        if age >= REMINDER_SECONDS:
            return inspect("INSPECT_EXISTING_WORKER", "Worker exists; inspect its evidence, never restart")
        return result("NO_ACTION", "Existing worker has recent progress")
    if row.get("record_version") == 2 and observed.get("worker_running") is not False:
        return inspect("VERIFY_WORKER_IDENTITY", "Worker absent/unknown is not confirmed stopped; no takeover")
    if state == "READY":
        return result("DISPATCH_READY", "Ready task may be offered to its owner; this is not launch authority")
    if state == "DELIVERED":
        return inspect("VERIFY_DELIVERY_ARTIFACT", "Producer reports delivery; verify exact artifact")
    if age < ACCEPT_REVIEW_SECONDS:
        return result("NO_ACTION", "Recent dispatch or actual progress")
    # A previous inspection/reminder before new progress does not count for this epoch.
    current_check = checked is not None and checked >= progress
    current_reminder = reminder is not None and reminder >= progress
    if not current_check:
        return inspect("INSPECT_RECEIVER_AND_ARTIFACT", "Inspect thread/tools and files before messaging")
    if observed.get("worker_running") is not False:
        return inspect("VERIFY_WORKER_IDENTITY", "No confirmed worker absence; inspect original ownership before messaging")
    if escalated is not None and escalated >= progress:
        return result("WAIT_R0_DECISION", "Escalation already delivered; no repeated receiver wakeups")
    if current_reminder and age >= ESCALATE_SECONDS and now - reminder >= ACCEPT_REVIEW_SECONDS:
        return result("ESCALATE_TO_R0", "One reminder produced no new evidence; choose a concrete disposition")
    if age >= REMINDER_SECONDS and not current_reminder:
        return result("REMIND_ONCE", "Send one scoped request for status/output; do not resend execution")
    return result("NO_ACTION", "Await next review without ACK loops")


def row_sha256(row):
    return hashlib.sha256(json.dumps(row, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=False).encode()).hexdigest()


def apply_event(row, event):
    """Pure public-owner reducer. Caller verifies facts and atomically persists its result.

    No IO, authentication, message sending, cloud control or ownership transfer.
    Events carry the exact row hash to prevent stale proposals overwriting new facts.
    """
    validate(row)
    if row.get("record_version") != 2:
        raise ValueError("Legacy records require explicit owner migration before event reduction")
    if event.get("binding") != binding(row):
        raise ValueError("Event binding mismatch")
    event_id = event.get("event_id")
    if not isinstance(event_id, str) or not event_id:
        raise ValueError("Missing event_id")
    digest = row_sha256(event)
    previous = row.get("event_receipts", {}).get(event_id)
    if previous is not None:
        if previous != digest:
            raise ValueError("Event ID reused for different evidence")
        return copy.deepcopy(row)
    if event.get("expected_row_sha256") != row_sha256(row):
        raise ValueError("Stale event; reread current owner row")
    at = epoch(event.get("at"), "event.at")
    if at < epoch(row.get("last_event_at", row.get("created_at", row.get("sent_at"))), "last_event_at"):
        raise ValueError("Out-of-order event")
    if not isinstance(event.get("evidence"), str) or not event["evidence"].strip():
        raise ValueError("Event needs verified evidence reference")
    kind = event.get("kind")
    state = row["state"]
    if (state in TERMINAL or state == "UNKNOWN") and not (state == "CONSUMED" and kind == "CLOSE"):
        raise ValueError("Terminal/paused/unknown task cannot be reopened by an event")
    updated = copy.deepcopy(row)
    if kind == "ACCEPT":
        if state not in {"READY", "SENT"}:
            raise ValueError("Acceptance requires a pending task")
        for field in ("scope", "next_action", "delivery", "blocked_reason"):
            if not isinstance(event.get(field), str) or (field != "blocked_reason" and not event[field].strip()):
                raise ValueError("Substantive acceptance requires " + field)
        updated.update(state="ACCEPTED", next_action=event["next_action"],
                       next_checkpoint=epoch(event.get("next_checkpoint"), "next_checkpoint"),
                       blocked_reason=event["blocked_reason"], acceptance_evidence=event["evidence"],
                       accepted_scope=event["scope"], expected_delivery=event["delivery"], last_progress_at=at)
    elif kind == "PROGRESS":
        if state not in {"ACCEPTED", "WORKING"}:
            raise ValueError("Progress requires substantive acceptance")
        marker = event.get("progress_identity")
        if not isinstance(marker, str) or not marker:
            raise ValueError("Progress requires an artifact/worker milestone identity")
        if marker in row.get("progress_identities", []):
            raise ValueError("Repeated status is not new progress")
        updated.setdefault("progress_identities", []).append(marker)
        updated.update(state="WORKING", last_progress_at=at)
    elif kind == "DELIVER":
        evidence = event["evidence"]
        updated.update(state="DELIVERED", last_progress_at=at)
        updated.setdefault("observation", {}).update(binding=binding(row),
                                                    delivery_verified=True, delivery_evidence=evidence)
        if "delivery_expires_at" in event:
            updated["observation"]["delivery_expires_at"] = epoch(event["delivery_expires_at"], "delivery_expires_at")
        updated["delivery_key"] = evaluate(updated, at)["delivery_key"]
    elif kind == "CONSUME":
        advice = evaluate(row, at)
        if advice["action"] != "DELIVER_AND_CONTINUE" or event.get("delivery_key") != advice["delivery_key"]:
            raise ValueError("Consumption requires current usable artifact and exact delivery key")
        updated.setdefault("consumed_delivery_keys", []).append(event["delivery_key"])
        updated.update(state="CONSUMED", consumption_evidence=event["evidence"], consumed_at=at)
    elif kind in {"CHECK", "REMIND", "ESCALATE"}:
        advice = evaluate(row, at)
        if kind in {"REMIND", "ESCALATE"}:
            required = {"REMIND": "REMIND_ONCE", "ESCALATE": "ESCALATE_TO_R0"}[kind]
            if advice["action"] != required or event.get("send_outcome") != "ACCEPTED_NOT_ACK":
                raise ValueError("Record only the eligible, actually accepted notification")
            updated[{"REMIND": "reminded_at", "ESCALATE": "escalated_at"}[kind]] = at
        updated.update(checked_at=at)
        # Observation alone must not acknowledge an external action or artifact consumption.
    elif kind == "SEND_RESULT":
        classified = classify_send_result(event.get("reply"))
        updated.update(classified)
        if classified["send_outcome"] == "ACCEPTED_NOT_ACK" and state == "READY":
            updated.update(state="SENT", sent_at=at)
    elif kind in {"BLOCK", "PAUSE", "UNKNOWN", "CLOSE"}:
        if kind == "BLOCK" and not event.get("blocked_reason"):
            raise ValueError("External block needs its real dependency")
        if kind == "PAUSE" and event.get("direct_user_instruction") is not True:
            raise ValueError("Pause requires a direct user instruction reference")
        updated["state"] = {"BLOCK": "BLOCKED_EXTERNAL", "PAUSE": "PAUSED_BY_USER",
                            "UNKNOWN": "UNKNOWN", "CLOSE": "CLOSED"}[kind]
        if kind == "BLOCK":
            updated["blocked_reason"] = event["blocked_reason"]
        updated["disposition_evidence"] = event["evidence"]
    else:
        raise ValueError("Unsupported handoff event")
    updated.setdefault("event_receipts", {})[event_id] = digest
    updated["last_event_at"] = at
    validate(updated)
    return updated


def evaluate_snapshot(snapshot, now):
    if not isinstance(snapshot, dict):
        raise ValueError("snapshot must be an object")
    if "handoffs" not in snapshot:
        raise ValueError("handoffs not initialized; missing coordination data is not zero pending work")
    rows = snapshot["handoffs"]
    if isinstance(rows, dict):
        rows = list(rows.values())
    if not isinstance(rows, list):
        raise ValueError("handoffs must be an array or object")
    now = epoch(now, "now")
    seen = set()
    actions = []
    diagnostics = []
    valid = {}
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get("handoff_id"), str):
            raise ValueError("Every row needs a unique handoff_id for recovery")
        identity = row["handoff_id"]
        if identity in seen:
            raise ValueError("Duplicate handoff_id")
        seen.add(identity)
        try:
            actions.append(evaluate(row, now))
            valid[identity] = row
        except (ValueError, KeyError, TypeError) as error:
            actions.append({"handoff_id": identity, "action": "RECOVER_RECORD", "reason": str(error),
                            "automatic_reassignment": False, "external_actions_performed": False})
        if row.get("record_version", 1) == 1 and row.get("state") not in TERMINAL:
            diagnostics.append({"handoff_id": identity, "kind": "LEGACY_FIELDS_NOT_INFERRED",
                                "missing": [key for key in V2_FIELDS if key not in row]})
    # depends_on contains only *unresolved* handoff IDs, maintained by the public owner.
    graph = {key: row.get("depends_on", []) for key, row in valid.items() if row["state"] not in TERMINAL}
    reach = {}
    for key in graph:
        pending, reached = list(graph[key]), set()
        while pending:
            target = pending.pop()
            if target not in reached:
                reached.add(target)
                pending.extend(graph.get(target, []))
        reach[key] = reached
    cycle_members = set()
    for key in sorted(graph):
        if key in reach[key] and key not in cycle_members:
            group = sorted(other for other in graph if other in reach[key] and key in reach[other])
            cycle_members.update(group)
            diagnostics.append({"kind": "DEPENDENCY_CYCLE", "handoff_ids": group,
                                "next_action": "R0 assigns one concrete interface or removes an invalid dependency"})
    owners = {}
    for key, row in valid.items():
        owner = row.get("owner", row.get("receiver"))
        if owner and row["state"] in {"ACCEPTED", "WORKING"}:
            owners.setdefault(owner, []).append(key)
    # A damaged active owner row is not evidence that its write slot is free.
    for row in rows:
        owner = row.get("owner", row.get("receiver"))
        if row["handoff_id"] not in valid and owner and row.get("state") not in TERMINAL:
            owners.setdefault(owner, []).append(row["handoff_id"])
    for owner, active in owners.items():
        if len(active) > 1:
            diagnostics.append({"kind": "OWNER_MULTIPLE_ACTIVE_TASKS", "owner": owner, "handoff_ids": active})
    offered_owners = set(owners)

    def replace_action(advice, row, action, reason):
        key = row_sha256([binding(row), action, row.get("last_progress_at"),
                          row.get("depends_on", []), owners.get(row.get("owner", row.get("receiver")), [])])
        duplicate = key == row.get("last_action_key")
        advice.update(action="NO_ACTION" if duplicate else action,
                      reason="Already handled this queue/dependency evidence" if duplicate else reason,
                      action_key=key)
    for advice in actions:
        row = valid.get(advice["handoff_id"])
        if row is None or row["state"] in TERMINAL:
            continue
        if advice["action"] in {"DISPATCH_READY", "REMIND_ONCE", "ESCALATE_TO_R0", "INSPECT_RECEIVER_AND_ARTIFACT"}:
            if row["handoff_id"] in cycle_members:
                replace_action(advice, row, "RESOLVE_DEPENDENCY_CYCLE", "R0 must break the explicit wait cycle; no wakeup loop")
            elif row.get("depends_on"):
                replace_action(advice, row, "WAIT_DEPENDENCY_EVENT", "Wait only for the named unresolved inputs")
            elif advice["action"] == "DISPATCH_READY":
                owner = row.get("owner", row.get("receiver"))
                if owner in offered_owners:
                    replace_action(advice, row, "QUEUE_FOR_OWNER", "Owner has an accepted task or an earlier ready offer this review")
                else:
                    offered_owners.add(owner)
    summary = {}
    for item in actions:
        summary[item["action"]] = summary.get(item["action"], 0) + 1
    return {"schema": "doastra.handoff_review.v1", "observed_at": now,
            "mode": "READ_ONLY_ADVICE_NO_NETWORK_NO_STATE_WRITES", "actions": actions,
            "diagnostics": diagnostics, "summary": summary}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("--now", type=float, default=None)
    args = parser.parse_args()
    try:
        snapshot = json.loads(args.snapshot.read_text(encoding="utf-8-sig"))
        result = evaluate_snapshot(snapshot, time.time() if args.now is None else args.now)
    except (OSError, ValueError) as error:
        print(json.dumps({"error": str(error), "action": "RECOVER_REGISTRY",
                          "external_actions_performed": False}, ensure_ascii=False))
        raise SystemExit(2)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
