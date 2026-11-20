# Continue from Git and private artifacts

## Checkpoint and re-enter

1. In the named lane, use the last reviewed transfer or lane-branch SHA from the handoff. Follow [SETUP.md](SETUP.md) for a minimal checkout. Read the original scientific plan and [the transferred evidence index](evidence/README.md). Find the exact provider object and checksum in [ARTIFACTS.md](evidence/ARTIFACTS.md). Follow canonical source references in [SOURCE_MAP.md](SOURCE_MAP.md) when more code is required.
2. Run the commands below using your lane and exact checked-out SHA. They only read the local checkout and compact evidence. A source archive can run the evidence check without a Git expected-HEAD argument.

   ```bash
   : "${DOASTRA_LANE:?r0, a, b or act}"
   : "${DOASTRA_LANE_SHA:?reviewed commit for this exact checkout}"
   python3 devin/continuation_check.py --lane "$DOASTRA_LANE" --expect-head "$DOASTRA_LANE_SHA" --verify-evidence
   ```

3. Resume the lane's incomplete work from `devin/work/<lane>/HANDOFF.md` and the [first messages](FIRST_MESSAGES.md). Start with one explicit, independently verifiable action. End that package when verified, at its declared time budget, or when its external dependency is blocked. Publish the exact topic-branch SHA and compact handoff. Keep Git and provider receipts as durable recovery state. The session VM and old notebook alias can expire.

## Reconcile an existing research job

Read `.ops/PROJECT.md` and the original named owner's current handoff or receipt. A copied B snapshot is an offline baseline. The initial owner was `coordinator/codex-b-resume-20261117` on `codex/ab-b-bottleneck-20261111`. The original controller owns the live job, STOP and the next root. Obtain its current scope, guard/worker identity and process creation time or exact provider worker/session identity, observed time, last committed unit, and STOP status from the original owner. If you cannot verify these, set live status `UNKNOWN` and still complete authorized offline work. Never infer a takeover from a stale PID, missing alias, stale heartbeat, VM change, quota error or evidence of a completed earlier root.

When the same authorized Colab profile is already available, run `colab --help` and `colab status --help`, then `colab sessions` and `colab status -s "$DOASTRA_EXISTING_ALIAS"` with a 30-second shell timeout per call. Match the exact provider endpoint privately against the original owner's recorded identity. Redact authenticated endpoint URLs and tokens before reporting. Use the project's qualified read-only Contents/status path for worker outputs. Keep an active kernel free of injected `exec` calls. For Kaggle use the exact kernel and Save version from the evidence and the existing qualified reader in `.agents/skills/cloud-direct-write/references/kaggle-operations.md`. A latest-run slug or unversioned status can refer to a newer Save. Use at most one additional read-only retry against the same exact identity for a transient error, then record `UNKNOWN`.

If the original owner delegated only status, report the changed observation to R0 and the original owner through the project handoff. Real run-control transfer requires explicit authority for the named run, released or acknowledged original writer, STOP disposition from the owner, intact code/input/config identities, current provider quota and budget, and the last complete cloud checkpoint at its safe-unit boundary. Use the established project/Colab/Kaggle execution and recovery commands under that owner. Preserve immutable accepted units and retained UNKNOWN cases. If a runtime is gone or readback is missing, reconcile the OPENED/COMMITTED and release receipts before deciding whether any work is eligible. The existing owner applies frozen release policy. A Devin cloud session may continue engineering without these runtime grants.

## Reuse the existing Drive objects

See [CLOUD.md](CLOUD.md) for original provider entrypoints and storage routing.

- Prefer the transferred compact receipts and original project Drive pointers. Ask the owner for the minimum Drive access needed. In Drive use **Share** on the exact object or the narrow existing output folder and add an approved dedicated reader identity as **Viewer**, if organization policy permits. For an API read, use a short-lived access token scoped to `drive.metadata.readonly` for metadata, or the existing authorized reader route for content. Limit the account's object access independently of its OAuth scope. Provide access through the approved secret injection path. [Drive scopes](https://developers.google.com/workspace/drive/api/guides/api-specific-auth) · [Drive file metadata](https://developers.google.com/workspace/drive/api/reference/rest/v3/files)
- With an approved short-lived `DOASTRA_DRIVE_READ_ACCESS_TOKEN` already injected, choose the exact file ID listed in `devin/evidence/DRIVE_INDEX.json` and run the indexed checker below. This issues one metadata GET and leaves the archive in Drive. It checks the stored size, the recorded parent when available, and the provider metadata digest when available. Use the historical full-byte acceptance receipt to establish complete-byte readback.

  ```bash
  python3 devin/evidence/check_drive.py --file-id "$DOASTRA_DRIVE_ID"
  ```

- If policy precludes Devin access, the current authorized cloud owner can use the original Colab/Drive reader or the already-qualified Kaggle/Drive publisher path to query the object, stream and hash it within the cloud, or derive a small allowed summary for the requested analysis. Return only the file ID, bytes, SHA-256, readback time and pass status, and the bounded summary. No new archive copy, provider credential migration or whole-history upload is required. Full-byte verification occurs with the authorized cloud actor when the receipt is missing or the object changes. Preserve the existing archive's identity and previous accepted receipt. Use the [cloud direct write skill](../.agents/skills/cloud-direct-write/SKILL.md) and [Colab lifecycle guidance](../.agents/skills/doastra-colab/SKILL.md).
