# Interrupted recovery lock repair

Observed on 12 November 2026, Pacific time. Scope: local C2C connection control only; research workers and scientific records are unchanged.

## Cause and limits

The published `controller-recovery.lock` was zero bytes, last modified at `2026-11-07T06:13:32.4868819Z`. Process inspection found no live C2C lifecycle helper or bridge owner. Status reported `stale / process_exited`. Every automatic recovery failed while parsing the empty lock.

The previous implementation created the exclusive public filename before writing JSON. Interruption between creation and completed writing can leave this exact state. The empty file demonstrates incomplete publication; the evidence does not identify whether the original writer was terminated, crashed, or interrupted by another cause.

## Change

The lifecycle helper now writes the complete owner record to a unique candidate, flushes it with fsync, closes it, then atomically publishes the public filename using a no-replace hard link on local NTFS. Contending writers cannot replace an existing owner. A writer that dies before publication can leave a candidate, but that candidate does not block recovery. Unsupported filesystems or publication errors fail rather than silently using unsafe writes.

Owner PID, timestamp and nonce are validated before stale-owner recovery. A malformed legacy lock gets a bounded wait for a concurrent old writer; ownership uncertainty still refuses mutation. There is no automatic deletion of unknown locks. This installation's exact empty legacy lock was archived byte-for-byte only after current process inspection and a final length/timestamp check. Existing valid-owner recovery rules are retained; this change is not a proof of every possible stale-owner reclamation interleaving.

The source and deployed `dist/connection-runtime.mjs` were updated atomically. The existing GUI invokes the helper per operation, so the EXE and desktop shortcut do not need replacement. DNS, endpoint, Cloudflare credentials, auth tokens, VPN settings and certificate validation were preserved.

## Actual verification

- 36 Node regression checks passed. Eight new checks cover flushed publication, write/flush/link failures, existing-owner preservation, malformed metadata, a real child exiting before publication, and eight real processes contending for one name.
- The first manual restoration request returned `This operation was aborted`; it was not counted as successful. The already-running tray subsequently completed recovery. A later controlled `start` returned success with bridge PID 67076 and the fixed URL.
- Public `/health` returned 200 with workspace `422414d348a0`; protected-resource metadata returned 200; unauthenticated `/mcp` returned 401.
- The installed EXE `--verify` exited 0 and passed named binding, local identity, public health, OAuth metadata and MCP protection.
- All three inventoried auth/endpoint/tunnel JSON files retained their original SHA-256 values. The existing tray process remained running.
- Actual account-authorized ChatGPT file access was not tested because this session has no doforastra tool instance. This is connection verification, not a two-month uptime or power-loss guarantee.

The old empty lock is retained in the private ignored state directory under `controller-recovery.lock.incomplete-*`. No pairing code needs regeneration for this repair. Keep the existing desktop controller running for automatic recovery.
