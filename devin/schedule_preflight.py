"""Paste into a Devin Automation Python preflight. Reads one GitHub file."""

from datetime import datetime, timedelta, timezone
from http.client import HTTPSConnection, HTTPException
import json
import os
from pathlib import Path
import re
from urllib.parse import quote


REPO = "/repos/smartlotus/doastra-devin"
GATE_PATH = f"{REPO}/contents/devin/SCHEDULE_GATE.json?ref=main"
R0_REF_PATH = f"{REPO}/git/ref/heads/codex/devin-r0"
SCHEMA = "doastra-devin-wakeup-v1"
CHECKPOINT_SCHEMA = "doastra-devin-r0-checkpoint-v1"


def get_json(path, token, *, raw=True, allow_missing=False):
    connection = HTTPSConnection("api.github.com", timeout=12)
    try:
        connection.request("GET", path, headers={
            "Authorization": f"Bearer {token}",
            "Accept": "application/vnd.github.raw+json" if raw else "application/vnd.github+json",
            "User-Agent": "doastra-devin-schedule-preflight",
        })
        response = connection.getresponse()
        if response.status == 404 and allow_missing:
            return None
        if response.status != 200:
            raise ValueError(f"GitHub control read returned HTTP {response.status}")
        data = response.read(4097)
        if len(data) > 4096:
            raise ValueError("Gate exceeds 4096 bytes")
        return json.loads(data)
    finally:
        connection.close()


def gate_limit(gate, now):
    if not isinstance(gate, dict) or gate.get("schema") != SCHEMA:
        raise ValueError("Invalid wake-up gate schema")
    if gate.get("state") != "enabled":
        return None
    generation = gate.get("generation")
    rounds = gate.get("max_rounds")
    if type(generation) is not int or generation <= 0:
        raise ValueError("Invalid wake-up generation")
    if type(rounds) is not int or not 1 <= rounds <= 4:
        raise ValueError("An authorized wake-up allows one to four rounds")
    ticket = gate.get("ticket", "")
    expires_at = gate.get("expires_at")
    if not isinstance(ticket, str) or not re.fullmatch(r"r0-[a-z0-9-]{4,64}", ticket):
        raise ValueError("Invalid wake-up ticket")
    if not isinstance(expires_at, str) or not expires_at.endswith("Z"):
        raise ValueError("Expiry must be a UTC timestamp ending in Z")
    expiry = datetime.fromisoformat(expires_at[:-1] + "+00:00")
    return rounds if now < expiry <= now + timedelta(days=7) else None


def decide(gate, checkpoint, expected_head, state, now):
    rounds = gate_limit(gate, now)
    if rounds is None:
        return {"run": False, "reason": "Wake-up gate is disabled or outside its seven-day window"}, state
    if checkpoint is not None and not isinstance(checkpoint, dict):
        raise ValueError("Invalid R0 checkpoint object")
    if checkpoint is None or checkpoint.get("state") != "ready":
        return {"run": False, "reason": "No ready R0 checkpoint"}, state
    if checkpoint.get("schema") != CHECKPOINT_SCHEMA or not re.fullmatch(r"[0-9a-f]{40}", expected_head):
        raise ValueError("Invalid R0 checkpoint identity")
    generation = gate["generation"]
    if checkpoint.get("generation") != generation or checkpoint.get("ticket") != gate["ticket"]:
        return {"run": False, "reason": "Ready checkpoint is outside the authorized ticket"}, state
    sequence = checkpoint.get("sequence")
    if type(sequence) is not int or sequence < 1:
        raise ValueError("Invalid ready checkpoint sequence")
    if sequence > rounds:
        return {"run": False, "reason": "Wake-up reached the authorized checkpoint cap"}, state
    if not isinstance(checkpoint.get("next_action"), str) or not checkpoint["next_action"].strip():
        raise ValueError("A ready checkpoint requires an explicit next action")
    last_generation = state.get("last_dispatched_generation", 0)
    last_sequence = state.get("last_dispatched_sequence", 0)
    if type(last_generation) is not int or type(last_sequence) is not int:
        raise ValueError("Invalid dispatch state")
    if (generation, sequence) <= (last_generation, last_sequence):
        return {"run": False, "reason": "Checkpoint generation and sequence already dispatched"}, state
    item = {
        "id": f"doastra-r0-{generation}-{sequence}",
        "title": "DoAstra R0 bounded development wake-up",
        "generation": generation,
        "ticket": gate["ticket"],
        "expires_at": gate["expires_at"],
        "sequence": sequence,
        "expected_head": expected_head,
    }
    next_state = {"last_dispatched_generation": generation, "last_dispatched_sequence": sequence}
    return {"items": [item]}, next_state


def main():
    output_path = Path(os.environ["OUTPUT_FILE"])
    state_path = Path(os.environ["STATE_FILE"])
    token = os.environ.get("DOASTRA_GITHUB_READ_TOKEN")
    if not token:
        output_path.write_text(json.dumps({"run": False, "reason": "GitHub read secret unavailable"}), encoding="utf-8")
        return
    try:
        state = json.loads(state_path.read_text(encoding="utf-8"))
        if not isinstance(state, dict):
            raise ValueError("Invalid saved wake-up state")
        now = datetime.now(timezone.utc)
        gate = get_json(GATE_PATH, token)
        checkpoint, expected_head = None, ""
        if gate_limit(gate, now) is not None:
            ref = get_json(R0_REF_PATH, token, raw=False, allow_missing=True)
            if ref is not None:
                expected_head = ref["object"]["sha"]
                if not re.fullmatch(r"[0-9a-f]{40}", expected_head):
                    raise ValueError("Branch ref did not return a full commit SHA")
                path = f"{REPO}/contents/devin/work/r0/NEXT.json?ref={quote(expected_head)}"
                checkpoint = get_json(path, token, allow_missing=True)
        result, next_state = decide(gate, checkpoint, expected_head, state, now)
        output_path.write_text(json.dumps(result), encoding="utf-8")
        if next_state != state:
            state_path.write_text(json.dumps(next_state), encoding="utf-8")
    except (ValueError, OSError, HTTPException, KeyError, TypeError) as exc:
        raise SystemExit(f"Wake-up preflight failed ({type(exc).__name__}); no action was admitted") from None


if __name__ == "__main__":
    main()
