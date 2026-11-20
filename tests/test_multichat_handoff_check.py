import importlib.util
from pathlib import Path
import unittest

PATH = Path(__file__).resolve().parents[1] / "scripts/multichat/handoff_check.py"
SPEC = importlib.util.spec_from_file_location("handoff_check", PATH)
MOD = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MOD)


class HandoffReviewTests(unittest.TestCase):
    def test_tool_acceptance_is_not_receiver_ack(self):
        result = MOD.classify_send_result({"content": [{"type": "text", "text":
            '{"threadId":"receiver"}'}], "isError": False})
        self.assertEqual(result["send_outcome"], "ACCEPTED_NOT_ACK")
        self.assertFalse(result["receiver_acknowledged"])

    def test_cannot_steer_is_transport_failure_even_without_error_flag(self):
        result = MOD.classify_send_result({"content": [{"type": "text", "text":
            'Cannot steer conversation receiver without an active turn id'}]})
        self.assertEqual(result["send_outcome"], "FAILED_TRANSPORT")
        self.assertEqual(result["error_code"], "NO_ACTIVE_TURN")
        self.assertEqual(MOD.classify_send_result({"isError": True})["send_outcome"],
                         "FAILED_TRANSPORT")
        self.assertEqual(MOD.classify_send_result({})["send_outcome"], "UNKNOWN")

    def test_failed_send_needs_verified_file(self):
        row = self.row(send_outcome="FAILED_TRANSPORT")
        self.assertEqual(MOD.evaluate(row, 5000)["action"], "PERSIST_FAILED_DELIVERY")
        row["durable_delivery"] = {"path": "existing/queue.json", "sha256": "bad", "verified": True}
        self.assertEqual(MOD.evaluate(row, 5000)["action"], "PERSIST_FAILED_DELIVERY")
        row["durable_delivery"]["sha256"] = "a" * 64
        self.assertEqual(MOD.evaluate(row, 5000)["action"], "RECOVER_RECEIVER_FROM_DURABLE_HANDOFF")
        row["checked_at"] = 5000
        self.assertEqual(MOD.evaluate(row, 5100)["action"], "NO_ACTION")

    def test_failed_send_does_not_restart_worker_or_reopen_closed(self):
        row = self.row(send_outcome="FAILED_TRANSPORT", durable_delivery={
            "path": "existing/queue.json", "sha256": "a" * 64, "verified": True},
            observation={"worker_running": True})
        result = MOD.evaluate(row, 5000)
        self.assertEqual(result["action"], "INSPECT_EXISTING_WORKER")
        self.assertFalse(result["automatic_reassignment"])
        row["state"] = "CLOSED"
        self.assertEqual(MOD.evaluate(row, 5000)["action"], "NO_ACTION")

    def test_transport_failure_preserves_external_and_review_waits(self):
        row = self.row(send_outcome="FAILED_TRANSPORT", state="BLOCKED_EXTERNAL",
                       durable_delivery={"path": "queue.json", "sha256": "a" * 64, "verified": True})
        self.assertEqual(MOD.evaluate(row, 5000)["action"], "WAIT_EXTERNAL_EVENT")
        row.update(state="SENT", review_after=10000)
        self.assertEqual(MOD.evaluate(row, 5000)["action"], "NO_ACTION")
        row.pop("review_after")
        row.pop("durable_delivery")
        row["observation"] = {"worker_running": True}
        self.assertEqual(MOD.evaluate(row, 5000)["action"], "INSPECT_EXISTING_WORKER")

    def test_recovery_key_tracks_artifact_not_clock_or_progress(self):
        row = self.row(send_outcome="FAILED_TRANSPORT", durable_delivery={
            "path": "queue.json", "sha256": "a" * 64, "verified": True})
        first = MOD.evaluate(row, 5000)
        row["consumed_recovery_keys"] = [first["recovery_key"]]
        row["last_progress_at"] = 5500
        self.assertEqual(MOD.evaluate(row, 9000)["action"], "NO_ACTION")
        row["durable_delivery"]["sha256"] = "b" * 64
        self.assertEqual(MOD.evaluate(row, 9000)["action"], "RECOVER_RECEIVER_FROM_DURABLE_HANDOFF")
        row["durable_delivery"]["path"] = "new-queue.json"
        self.assertNotEqual(first["recovery_key"], MOD.evaluate(row, 9000)["recovery_key"])

    def row(self, **extra):
        result = dict(handoff_id="task/rev/source", state="SENT", sent_at=1000,
                      sender="main", receiver="storage", observation={"worker_running": False})
        result.update(extra)
        return result

    def test_silence_is_inspected_before_reminder(self):
        self.assertEqual(MOD.evaluate(self.row(), 5000)["action"], "INSPECT_RECEIVER_AND_ARTIFACT")

    def test_one_reminder_then_escalation(self):
        row = self.row(checked_at=2000)
        self.assertEqual(MOD.evaluate(row, 3000)["action"], "REMIND_ONCE")
        row["reminded_at"] = 3000
        self.assertEqual(MOD.evaluate(row, 3200)["action"], "NO_ACTION")
        self.assertEqual(MOD.evaluate(row, 5000)["action"], "ESCALATE_TO_R0")
        row["escalated_at"] = 5000
        self.assertEqual(MOD.evaluate(row, 9000)["action"], "WAIT_R0_DECISION")

    def test_artifact_without_reply_unlocks(self):
        row = self.row(observation={"delivery_verified": True, "delivery_evidence": "receipt/path#sha"})
        first = MOD.evaluate(row, 1200)
        self.assertEqual(first["action"], "DELIVER_AND_CONTINUE")
        row["last_action_key"] = first["action_key"]
        self.assertEqual(MOD.evaluate(row, 1300)["action"], "NO_ACTION")
        row["last_progress_at"] = 4000
        self.assertEqual(MOD.evaluate(row, 5000)["action"], "NO_ACTION")
        row["consumed_delivery_keys"] = [first["delivery_key"]]
        row["last_action_key"] = "unrelated_review"
        self.assertEqual(MOD.evaluate(row, 6000)["action"], "NO_ACTION")

    def test_delivered_claim_is_not_verified_result(self):
        self.assertEqual(MOD.evaluate(self.row(state="DELIVERED"), 5000)["action"], "VERIFY_DELIVERY_ARTIFACT")
        with self.assertRaises(ValueError):
            MOD.evaluate(self.row(observation={"delivery_verified": True}), 5000)

    def test_external_dependency_never_wakes_receiver(self):
        row = self.row(state="BLOCKED_EXTERNAL", checked_at=2000)
        self.assertEqual(MOD.evaluate(row, 9000)["action"], "WAIT_EXTERNAL_EVENT")

    def test_live_worker_not_reassigned_for_silence(self):
        result = MOD.evaluate(self.row(observation={"worker_running": True}), 9000)
        self.assertEqual(result["action"], "INSPECT_EXISTING_WORKER")
        self.assertFalse(result["automatic_reassignment"])

    def test_worker_respects_review_point_and_can_be_inspected_again(self):
        row = self.row(observation={"worker_running": True}, review_after=10000)
        self.assertEqual(MOD.evaluate(row, 3000)["action"], "NO_ACTION")
        row.pop("review_after")
        first = MOD.evaluate(row, 3000)
        self.assertEqual(first["action"], "INSPECT_EXISTING_WORKER")
        row.update(last_action_key=first["action_key"], checked_at=3000)
        self.assertEqual(MOD.evaluate(row, 3200)["action"], "NO_ACTION")
        self.assertEqual(MOD.evaluate(row, 9000)["action"], "INSPECT_EXISTING_WORKER")

    def test_unverified_delivery_and_unknown_send_can_be_rechecked(self):
        for extra, expected in [({"state": "DELIVERED"}, "VERIFY_DELIVERY_ARTIFACT"),
                                ({"send_outcome": "UNKNOWN"}, "VERIFY_MESSAGE_DELIVERY")]:
            row = self.row(**extra)
            first = MOD.evaluate(row, 3000)
            self.assertEqual(first["action"], expected)
            row.update(last_action_key=first["action_key"], checked_at=3000)
            self.assertEqual(MOD.evaluate(row, 3200)["action"], "NO_ACTION")
            self.assertEqual(MOD.evaluate(row, 9000)["action"], expected)

    def test_new_progress_cancels_stale_inspection_and_reminder(self):
        row = self.row(state="WORKING", checked_at=2000, reminded_at=3000,
                       escalated_at=4000,
                       observation={"last_progress_at": 4500, "worker_running": False})
        self.assertEqual(MOD.evaluate(row, 5000)["action"], "NO_ACTION")
        self.assertEqual(MOD.evaluate(row, 6000)["action"], "INSPECT_RECEIVER_AND_ARTIFACT")
        row['checked_at'] = 6000
        self.assertEqual(MOD.evaluate(row, 6500)["action"], "REMIND_ONCE")

    def test_unknown_send_must_not_blindly_resend(self):
        self.assertEqual(MOD.evaluate(self.row(send_outcome="UNKNOWN"), 5000)["action"], "VERIFY_MESSAGE_DELIVERY")

    def test_explicit_review_point_and_future_clock(self):
        self.assertEqual(MOD.evaluate(self.row(review_after=10000), 5000)["action"], "NO_ACTION")
        self.assertEqual(MOD.evaluate(self.row(sent_at=6000), 5000)["action"], "CHECK_CLOCK")

    def test_closed_stays_closed_and_duplicates_rejected(self):
        self.assertEqual(MOD.evaluate(self.row(state="CLOSED"), 9000)["action"], "NO_ACTION")
        self.assertEqual(MOD.evaluate(self.row(state="PAUSED_BY_USER"), 9000)["action"], "NO_ACTION")
        with self.assertRaises(ValueError):
            MOD.evaluate_snapshot({"handoffs": [self.row(), self.row()]}, 5000)

    def test_missing_registry_is_not_empty_queue(self):
        with self.assertRaises(ValueError):
            MOD.evaluate_snapshot({}, 5000)
        self.assertEqual(MOD.evaluate_snapshot({"handoffs": []}, 5000)["actions"], [])

    def v2(self, **changes):
        row = self.row(record_version=2, task_id="task", revision="r2", input_identity="sha256:" + "a"*64,
                       owner="storage", next_action="produce interface", next_checkpoint=1100,
                       resume_trigger="exact interface arrival", blocked_reason="", state="READY")
        row.update(changes)
        row["observation"] = dict(row.get("observation", {}), binding=MOD.binding(row))
        return row

    def event(self, row, kind, **changes):
        event = dict(event_id=kind + "/" + str(len(row.get("event_receipts", {}))), kind=kind,
                     binding=MOD.binding(row), expected_row_sha256=MOD.row_sha256(row),
                     at=5000 + len(row.get("event_receipts", {})), evidence="verified/receipt.json#sha256")
        event.update(changes)
        return event

    def test_verified_artifact_beats_failed_or_unknown_notification(self):
        for outcome in ("FAILED_TRANSPORT", "UNKNOWN", "ACCEPTED_NOT_ACK"):
            row = self.row(send_outcome=outcome, review_after=10000,
                           observation={"delivery_verified": True, "delivery_evidence": "exact#sha"})
            self.assertEqual(MOD.evaluate(row, 5000)["action"], "DELIVER_AND_CONTINUE")

    def test_ready_dispatch_is_advice_and_worker_unknown_is_inspected(self):
        row = self.v2()
        self.assertEqual(MOD.evaluate(row, 5000)["action"], "DISPATCH_READY")
        row["observation"]["worker_running"] = None
        self.assertEqual(MOD.evaluate(row, 5000)["action"], "VERIFY_WORKER_IDENTITY")
        row["state"] = "UNKNOWN"
        self.assertEqual(MOD.evaluate(row, 5000)["action"], "RECONCILE_UNKNOWN")

    def test_unknown_worker_never_gets_silence_reminder(self):
        row = self.row(checked_at=2000, observation={})
        self.assertEqual(MOD.evaluate(row, 5000)["action"], "VERIFY_WORKER_IDENTITY")

    def test_external_unknown_notification_never_wakes_receiver(self):
        row = self.row(state="BLOCKED_EXTERNAL", send_outcome="UNKNOWN")
        self.assertEqual(MOD.evaluate(row, 5000)["action"], "WAIT_EXTERNAL_EVENT")

    def test_expired_delivery_is_not_consumable(self):
        row = self.v2(state="DELIVERED", observation={"delivery_verified": True,
                     "delivery_evidence": "exact#sha", "delivery_expires_at": 3000})
        self.assertEqual(MOD.evaluate(row, 5000)["action"], "REFRESH_DELIVERY_INPUT")
        with self.assertRaises(ValueError):
            MOD.apply_event(row, self.event(row, "CONSUME", delivery_key="old"))

    def test_revision_or_input_change_invalidates_observation(self):
        row = self.v2(observation={"delivery_verified": True, "delivery_evidence": "exact#sha"})
        for field in ("revision", "input_identity", "owner"):
            changed = dict(row, **{field: "changed"})
            with self.assertRaises(ValueError):
                MOD.evaluate(changed, 5000)

    def test_delivery_key_binds_identity_and_not_progress(self):
        row = self.v2(observation={"delivery_verified": True, "delivery_evidence": "exact#sha"})
        first = MOD.evaluate(row, 5000)
        row.update(last_progress_at=5100, last_action_key=first["action_key"])
        # Recording a suggestion does not prove the downstream consumer committed it.
        self.assertEqual(MOD.evaluate(row, 6000)["action"], "DELIVER_AND_CONTINUE")
        for field in ("revision", "input_identity"):
            changed = dict(row, **{field: "changed"})
            changed["observation"] = dict(row["observation"], binding=MOD.binding(changed))
            self.assertNotEqual(first["delivery_key"], MOD.evaluate(changed, 6000)["delivery_key"])

    def test_full_lifecycle_duplicate_consumption_and_closed_replay(self):
        row = self.v2()
        accepted = self.event(row, "SEND_RESULT", reply={"content": [{"type": "text", "text": '{"threadId":"storage"}'}]})
        row = MOD.apply_event(row, accepted)
        self.assertEqual(row["state"], "SENT")
        self.assertFalse(row["receiver_acknowledged"])
        with self.assertRaises(ValueError):
            MOD.apply_event(row, self.event(row, "ACCEPT"))
        row = MOD.apply_event(row, self.event(row, "ACCEPT", scope="own code", next_action="implement",
                              delivery="result.json", blocked_reason="", next_checkpoint=6000))
        row = MOD.apply_event(row, self.event(row, "PROGRESS", progress_identity="worker/creation/milestone-sha"))
        self.assertEqual(row["state"], "WORKING")
        row = MOD.apply_event(row, self.event(row, "DELIVER"))
        advice = MOD.evaluate(row, 5100)
        self.assertEqual(advice["action"], "DELIVER_AND_CONTINUE")
        consume = self.event(row, "CONSUME", delivery_key=advice["delivery_key"])
        consumed = MOD.apply_event(row, consume)
        self.assertEqual(consumed["state"], "CONSUMED")
        self.assertEqual(MOD.apply_event(consumed, consume), consumed)
        self.assertEqual(MOD.evaluate(consumed, 10000)["action"], "NO_ACTION")
        closed = MOD.apply_event(consumed, self.event(consumed, "CLOSE"))
        self.assertEqual(closed["state"], "CLOSED")
        with self.assertRaises(ValueError):
            MOD.apply_event(closed, self.event(closed, "DELIVER"))

    def test_stale_event_and_reused_event_id_cannot_overwrite(self):
        row = self.v2()
        event = self.event(row, "CHECK")
        updated = MOD.apply_event(row, event)
        with self.assertRaises(ValueError):
            MOD.apply_event(updated, dict(event, event_id="different"))
        with self.assertRaises(ValueError):
            MOD.apply_event(updated, dict(event, evidence="changed"))
        with self.assertRaises(ValueError):
            MOD.apply_event(row, dict(event, binding=["wrong"]))

    def test_progress_report_cannot_reset_silence_clock(self):
        row = self.v2(state="WORKING", last_progress_at=2000, checked_at=4000,
                      reminded_at=4500, escalated_at=5000, progress_identities=["same"])
        checked = MOD.apply_event(row, self.event(row, "CHECK", at=6000))
        self.assertEqual(checked["last_progress_at"], 2000)
        self.assertEqual(MOD.evaluate(checked, 9000)["action"], "WAIT_R0_DECISION")
        with self.assertRaises(ValueError):
            MOD.apply_event(row, self.event(row, "PROGRESS", progress_identity="same"))
        changed = MOD.apply_event(row, self.event(row, "PROGRESS", progress_identity="new-milestone", at=6000))
        self.assertEqual(MOD.evaluate(changed, 6500)["action"], "NO_ACTION")

    def test_pending_queue_and_conflicting_owner_do_not_duplicate_dispatch(self):
        busy = self.v2(handoff_id="busy", state="WORKING")
        queued = self.v2(handoff_id="queued")
        free = self.v2(handoff_id="free", owner="independent")
        result = MOD.evaluate_snapshot({"handoffs": [busy, queued, free]}, 5000)
        self.assertEqual(result["actions"][1]["action"], "QUEUE_FOR_OWNER")
        self.assertEqual(result["actions"][2]["action"], "DISPATCH_READY")
        duplicate = self.v2(handoff_id="other-active", state="ACCEPTED")
        result = MOD.evaluate_snapshot({"handoffs": [busy, duplicate]}, 5000)
        self.assertEqual(result["diagnostics"][0]["kind"], "OWNER_MULTIPLE_ACTIVE_TASKS")

    def test_cycle_and_missing_dependency_do_not_stall_independent_ready(self):
        rows = [self.v2(handoff_id="a", depends_on=["b"]), self.v2(handoff_id="b", depends_on=["a"]),
                self.v2(handoff_id="c", depends_on=["missing"]), self.v2(handoff_id="d", owner="other")]
        result = MOD.evaluate_snapshot({"handoffs": rows}, 5000)
        self.assertEqual([a["action"] for a in result["actions"]],
                         ["RESOLVE_DEPENDENCY_CYCLE", "RESOLVE_DEPENDENCY_CYCLE", "WAIT_DEPENDENCY_EVENT", "DISPATCH_READY"])
        self.assertEqual(result["diagnostics"][0]["handoff_ids"], ["a", "b"])

    def test_one_invalid_record_does_not_hide_other_batch_entries(self):
        bad = self.v2(handoff_id="bad")
        bad.pop("revision")
        result = MOD.evaluate_snapshot({"handoffs": [bad, self.v2(handoff_id="good", owner="independent")]}, 5000)
        self.assertEqual([a["action"] for a in result["actions"]], ["RECOVER_RECORD", "DISPATCH_READY"])

    def test_legacy_delivery_keys_remain_compatible(self):
        import hashlib, json
        row = self.row(observation={"delivery_verified": True, "delivery_evidence": "exact#sha"})
        expected = hashlib.sha256(json.dumps([row["handoff_id"], "DELIVER_AND_CONTINUE", "exact#sha"],
                                            separators=(",", ":")).encode()).hexdigest()
        self.assertEqual(MOD.evaluate(row, 5000)["delivery_key"], expected)

    def test_reducer_is_pure_and_pause_requires_human_evidence(self):
        row = self.v2()
        before = MOD.row_sha256(row)
        with self.assertRaises(ValueError):
            MOD.apply_event(row, self.event(row, "PAUSE"))
        paused = MOD.apply_event(row, self.event(row, "PAUSE", direct_user_instruction=True))
        self.assertEqual(MOD.evaluate(paused, 9000)["action"], "NO_ACTION")
        self.assertEqual(MOD.row_sha256(row), before)

    def test_batch_offers_only_one_ready_task_per_owner(self):
        rows = [self.v2(handoff_id="one"), self.v2(handoff_id="two"),
                self.v2(handoff_id="three", owner="other")]
        result = MOD.evaluate_snapshot({"handoffs": rows}, 5000)
        self.assertEqual([a["action"] for a in result["actions"]],
                         ["DISPATCH_READY", "QUEUE_FOR_OWNER", "DISPATCH_READY"])

    def test_malformed_transport_reply_is_unknown(self):
        for reply in (None, {"content": None}, {"content": [{"type": "text", "text": None}]}):
            self.assertEqual(MOD.classify_send_result(reply)["send_outcome"], "UNKNOWN")

    def test_v2_durable_fallback_requires_current_binding(self):
        row = self.v2(send_outcome="FAILED_TRANSPORT", durable_delivery={
            "path": "queue.json", "sha256": "a"*64, "verified": True})
        self.assertEqual(MOD.evaluate(row, 5000)["action"], "PERSIST_FAILED_DELIVERY")
        row["durable_delivery"]["binding"] = MOD.binding(row)
        recovery = MOD.evaluate(row, 5000)
        self.assertEqual(recovery["action"], "RECOVER_RECEIVER_FROM_DURABLE_HANDOFF")
        row["last_action_key"] = recovery["action_key"]
        self.assertEqual(MOD.evaluate(row, 6000)["action"], "RECOVER_RECEIVER_FROM_DURABLE_HANDOFF")
        row["consumed_recovery_keys"] = [recovery["recovery_key"]]
        self.assertEqual(MOD.evaluate(row, 6000)["action"], "NO_ACTION")

    def test_owner_queue_action_does_not_consume_future_dispatch(self):
        busy = self.v2(handoff_id="busy", state="WORKING")
        waiting = self.v2(handoff_id="waiting")
        advice = MOD.evaluate_snapshot({"handoffs": [busy, waiting]}, 5000)["actions"][1]
        waiting["last_action_key"] = advice["action_key"]
        self.assertEqual(MOD.evaluate_snapshot({"handoffs": [busy, waiting]}, 6000)["actions"][1]["action"], "NO_ACTION")
        busy["state"] = "CONSUMED"
        self.assertEqual(MOD.evaluate_snapshot({"handoffs": [busy, waiting]}, 7000)["actions"][1]["action"], "DISPATCH_READY")

    def test_invalid_owner_record_keeps_write_slot_occupied(self):
        invalid = self.v2(handoff_id="bad", state="WORKING")
        invalid.pop("input_identity")
        waiting = self.v2(handoff_id="waiting")
        actions = MOD.evaluate_snapshot({"handoffs": [invalid, waiting]}, 5000)["actions"]
        self.assertEqual([a["action"] for a in actions], ["RECOVER_RECORD", "QUEUE_FOR_OWNER"])


if __name__ == "__main__":
    unittest.main()
