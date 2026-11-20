# pkg17 execution checklist (option A — sealed protocol)

Prereqs (provisioned before run):
- [ ] `DOASTRA_DRIVE_OAUTH_BUNDLE` re-minted with **drive.write** scope
      (current bundle is `drive.readonly` — verified via tokeninfo)
- [ ] `DOASTRA_COLAB_ACCOUNT_TOKEN` — colab_cli account token for the
      authorized account (`token.json` equivalent)
- [ ] `RENDER_PROFILE_PACKET_001.json` vendored (packet template for
      `prepare_conditional_pilot.packet_for()` — needed to mint
      contract_ids byte-exact)
- [ ] Colab balance ≥ 41.4 CU for the 5 remaining roots
      (5 × 4320 s lease = 21600 s at 4 CU/h rate → ≥27 CU after
      roots 01–03; re-check `minimum_colab_balance_cu` formula)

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
