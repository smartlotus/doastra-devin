# Optional Devin wake-up for continuity

Devin schedules wake a development coordinator when there is another explicitly bounded step. The existing provider worker owns its own compute, uploads, STOP and release. A wake-up never acquires the original run writer, raises a budget, creates a new VM, relaunches a job, or advances a scientific gate. The transfer ships with [its wake-up gate](SCHEDULE_GATE.json) disabled. The first four sessions can use the branch and artifact continuation procedure before any schedule is enabled.

## Configure from the Devin account

In **Automations → Create automation**, use the following settings when the account offers them. New schedules use the **Schedule** trigger. The old Scheduled Sessions page is for managing legacy entries. Create one automation for this repository, with a single R0 action. [Devin Automations](https://docs.devin.ai/product-guides/automations) · [Scheduled Sessions](https://docs.devin.ai/product-guides/scheduled-sessions)

| Field | Value |
|---|---|
| Name | DoAstra R0 bounded continuation |
| Trigger | Schedule → Every day, 10:30, `Asia/Shanghai`. Use a 24-hour interval until the pilot cadence is accepted. |
| Preflight | Run a script → Python (Minimal), timeout 30 seconds. Paste all of [schedule_preflight.py](schedule_preflight.py). Attach `DOASTRA_GITHUB_READ_TOKEN` with transfer-repo **Contents: read**. Allow `api.github.com` under the applicable network policy. Use the built-in preflight test to confirm the disabled gate returns a skip, then confirm that a reviewed enabled test ticket gives exactly one item. |
| Action | Start session → paste the prompt below. If available, tag `doastra-r0-wake`. Keep one action. |
| Limits | Set a session spend/ACU cap so that the sum across all enabled rounds stays within the owner's approved amount. Use a rate limit of at most one invocation per day if the account supports that window. Turn on queueing and set concurrent runs to `1`, queue depth `1`, or the lowest supported depth. |

Use Script Preflight where the UI offers it. `STATE_FILE` records the last dispatched generation and sequence; the native automation also deduplicates that pair as a stable item ID. Each ticket expires within seven days and permits one to four rounds. An active or stopped cursor, expired gate, unchanged dispatched sequence, or no work produces no agent session. Each round has at most one automatic attempt. A failure after admission leaves the exact cursor and activity available for reconciliation. **Run now** bypasses preflight, so test in the script editor. The action rejects missing or stale item data. Clearing preflight state also erases handled-item history. [Preflight script contract](https://docs.devin.ai/product-guides/automations#script-input-and-output) · [Automation limits](https://docs.devin.ai/product-guides/automations#limits-and-safeguards)

If **Run a script** is unavailable, use the existing R0 session and send it the same bounded handoff when there is verified work. For later deployment with no separate script, use **Schedule → Run once** and a reviewed prompt carrying the explicit ticket and expiry. Keep any previously queued session separate from the active owner; do not create parallel timers in the four lanes. A session that cannot see the original provider performs authorized offline work and reports the missing access.

## Enable a bounded series

Once the owner authorizes the period and total cost, R0 records the bounded package and permitted engineering successor in `.ops/PROJECT.md` or a reviewed work-package file referenced there. Through the existing integration path the coordinator updates `devin/SCHEDULE_GATE.json` on private `main` once for the period. Set `state` to `enabled`, choose a new `r0-...` `ticket`, increase `generation`, set `max_rounds` between 1 and 4, and set a future RFC 3339 UTC `expires_at` ending in `Z` at most seven days out. The pilot R0 prepares `devin/work/r0/NEXT.json` on `codex/devin-r0` with matching `ticket` and `generation`, `state: "ready"`, `sequence: 1`, `owner: ""`, and `next_action` naming the first scoped step and its evidence. Publish that topic branch and release the manual R0 assignment before enabling the schedule.

The automation reads the gate on `main`, resolves the exact topic commit, and reads the R0 cursor at that SHA. Each successor is published as part of the previous authorized R0 round's topic-branch checkpoint, with no further edits to `main`. The new session atomically claims the remote topic branch via a fast-forward-only push and verifies that push before touching the assigned work. The cursor serializes only the scheduled development branch. Compare the current original owner and STOP separately for any read-only provider reconciliation. When scope is complete or paused, omit a successor so the cursor reaches `stopped`. On user pause, disable the automation as well and steer any currently active Devin session to its safe stopping point. A coordinator can restore a stale active development cursor after verifying the old Devin session has ended, reconciling its pushed checkpoint and explicitly authorizing the recovered scope. Token expiry or withdrawal stops admission. Account policy, spend limits and any scientific writer delegation remain with the authorized account and project owner. [GitHub Contents API](https://docs.github.com/en/rest/repos/contents#get-repository-content)

## Claim and checkpoint one round

Use the attached item's SHA and the real current Devin session ID. In a fresh checkout, fetch and confirm both refs without refreshing full history. Read the current gate with `git show FETCH_HEAD:devin/SCHEDULE_GATE.json` after the first fetch and check ticket, generation, expiry and bounds. Abort if a manual owner is still working the lane.

```bash
set -eu
git fetch --depth=1 --no-tags origin refs/heads/main
git show FETCH_HEAD:devin/SCHEDULE_GATE.json
git fetch --depth=1 --no-tags origin refs/heads/codex/devin-r0
test "$(git rev-parse FETCH_HEAD)" = "$DOASTRA_EXPECTED_HEAD"
git switch -c codex/devin-r0 "$DOASTRA_EXPECTED_HEAD"
python3 devin/r0_checkpoint.py claim --owner "$DOASTRA_SESSION_ID" --expected-head "$DOASTRA_EXPECTED_HEAD"
git add -- devin/work/r0/NEXT.json
git commit -m 'Claim Devin R0 development checkpoint'
git push origin HEAD:refs/heads/codex/devin-r0
test "$(git ls-remote origin refs/heads/codex/devin-r0 | cut -f1)" = "$(git rev-parse HEAD)"
```

If the claim push loses a race, stop without retrying. Reread the gate after the claim and before work. If disabled or expired, close the claimed cursor with `finish` and no successor. At completion, write `devin/work/r0/HANDOFF.md` with actual checks and source/receipt identities. Run `python3 devin/r0_checkpoint.py finish --owner "$DOASTRA_SESSION_ID" --next-action "$DOASTRA_NEXT_ACTION"` only for one already-authorized ready successor within the cap, or omit `--next-action` to stop at scope completion or a missing prerequisite. Stage the cursor, handoff and exact R0 changes together. Commit, fast-forward push and verify the remote SHA before ending the session. Preserve the same active branch and owner while any checkpoint push is unresolved. Use a new round only after reconciling a genuine failure with the coordinator.

Run `python3 -B devin/tests/test_r0_schedule.py` to verify two consecutive shallow-checkout rounds, duplicate prevention, competing branch claims, expiry and exit against a temporary local Git remote. This fixture uses no Devin, GitHub API, Drive or compute credentials.

## Action prompt

```text
DoAstra R0 bounded development wake-up. Use private repository smartlotus/doastra-devin. Require the appended preflight item with generation, ticket, sequence, expires_at and expected_head. If absent, end without action. Fetch only main and codex/devin-r0. Read devin/SCHEDULE_GATE.json at current main and confirm ticket, generation, expiry, round cap and authorization. Read devin/work/r0/NEXT.json at exact expected_head and confirm the ready cursor matches and names one authorized action. If a named R0 session already owns that action or evidence cannot establish exclusive development ownership, end without writing. Follow devin/SCHEDULE.md to claim the exact topic branch with your unique Devin session ID, using a fast-forward-only Git push. If push fails, end without work. Recheck the gate before work.

Read root AGENTS.md, .ops/PROJECT.md, .ops/PROTOCOL.md, the complete .agents/skills/doastra-research/SKILL.md and applicable references. Follow devin/CONTINUATION.md, devin/SOURCE_MAP.md and devin/evidence/ARTIFACTS.md. Verify the source and the previous R0 checkpoint from Git. When available, read only the named existing job's exact provider/Drive receipt. Preserve current STOP and original owner. If status is unavailable, report UNKNOWN and advance an independent scoped offline development action when possible. No provider compute or publication, no restart or replay, no direct main commit or merge, no credential changes.

Complete one named engineering or previously authorized read-only reconciliation action. End after its first independently verifiable checkpoint, within 30 active minutes and the administrator-configured spend limit. With the finish command in devin/SCHEDULE.md, publish a ready cursor for the next sequence only when the existing authorized work package supplies an eligible successor within the cap; otherwise publish stopped. Commit the cursor and compact handoff together on the same scoped branch and verify the remote SHA. If there is no eligible work, the ticket is stale, ownership is unclear, or an external decision is necessary, end and report the exact condition. Do not send messages to other services or spawn another automation or session.
```
