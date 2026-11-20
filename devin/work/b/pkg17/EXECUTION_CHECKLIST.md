# pkg17 execution checklist (option A — sealed protocol)

## Credential state — VERIFIED 2026-11-20 on this lane
- [x] `DOASTRA_COLAB_TOKEN_JSON` refreshes → all 7 scopes minted
      (openid, userinfo.profile/email, cloud-platform, colaboratory,
      drive.file, drive.readonly). drive.file covers archive upload.
- [x] `GET /tun/m/assignments` → 0 assignments (idle)
- [x] `GET /tun/m/ccu-info` → **balance 197.47 CU** ≥ needed (~27 CU);
      T4 in eligible accelerators
- [ ] `DOASTRA_DRIVE_WRITE_OAUTH_BUNDLE` lives in R0's scope, not this
      lane — redundant anyway (colab token's drive.file covers uploads
      of app-created files)

## Remaining blockers (verified in source)
- [ ] **Render-profile runtime state not vendored**: `start_root()`
      reads `.runtime/ab_b_local_20261110/near_goal_colab_render_profile_001/{RENDER_PROFILE_PACKET_001.json,COLAB_CONTRACT_001.json,INDEPENDENT_AUDIT.json}` —
      packet template + storage folder_id + shared_transaction +
      ticket_sha256 + owner_thread. Zero "render" members in the
      vendored ab_b_local_20261110 EVIDENCE.tar (383 members); the
      colab_20261120 "RENDER_PROFILE.tar" is a 94 B probe, name lies.
      Owner must vendor that run dir.
- [ ] **Operator stack is Windows-only** — hard guards:
      `windows_account_v1.load_sdk` (win32 raise), `windows_guard_v1`
      (same-OS guard + Windows launcher), `wsl_short_transaction_v1`
      (win32), `transport.route()` (requires existing 127.0.0.1 proxy;
      none on this VM), `transport.runtime()` (SDK pinned to
      `.runtime/colab_cli_20261020/venv/lib/python3.12/site-packages`),
      `drive_relay.drive_session` (reads `%APPDATA%/rclone.conf` +
      requires loopback proxy 127.0.0.1:1095).
      A Linux port means reimplementing the dispatch chain —
      substantial and receipt-risk. Owner-side `start_root(4..8)`
      is the lower-risk path.

Per root i in 4..8, sequential:
1. `python3.11 devin/work/b/pkg17/execute_root.py --root i`
   (verify stage receipt, then `prepare_conditional_pilot.start_root(i)`)
2. Confirm receipts: GUARD_DISPATCH, WORKER_OPENED, TERMINAL.json
   (COLAB_CONDITIONAL_ROOT_COMPLETE), ARCHIVE_ACCEPTANCE
   (FULL_BYTE_SHA256_PASS), RELEASE_CONFIRMED
3. `python3.11 devin/work/b/validate_root_audit.py <audit>` after
   producing each INDEPENDENT_AUDIT.json (drop-in, proven on roots 01-03)
4. Message R0 after each root's archive acceptance + release — per the
   work order — before launching the next root

Bounds enforced (stop-new-compute before deadline):
- active_seconds ≤ 4080 (worker-side), lease_seconds ≤ 4320 (paid)
- per-root caps: resets 8, controls 8000, physics_steps 400000,
  fte/native 1342 each, teacher/optimizer 0
- ~240 s reserved for archive + release

Do NOT open validation (32) or confirmation (128) sealed sets.
Missing units stay counted in the 64-cell denominator — never retried
silently (transport_retry requires the predecessor receipts).
