# Smol initial publication diagnostic revision

This is a new S module. Do not change, restart or import it into the closed R2C
source/run. The original Smol owner integrates it into a separately frozen
revision and keeps its allocation, guard, attempt and scientific control.
S does not allocate a CPU/GPU qualification VM.

Confirmed source defects in the old bridge:

1. `storage.py:promote_private` captures the CLI child stdout/stderr, then discards
   both. Its RuntimeError says details were retained privately, but that function
   has no persistence operation for the captured outputs.
2. Existing public `controller_access.tick` catches that exception, returns
   reason/error_type and deletes the unconfirmed ephemeral local candidate.
3. Smol `renew_access` looks for candidate JSON before checking `sync_allowed`.
   Failure therefore becomes `Published actual short credential not found`,
   masking the first stage and the T1 decision. Candidate absence after this
   cleanup does not prove an upload was never attempted.

This explains evidence loss and the terminal symptom. It does not identify the
original subprocess/provider failure: promotion execution remains UNKNOWN.
R2C history has only assignment/initialize, which is not proof of nonexecution.
Current Smol private SDK files/locks and both scripts have current user+SYSTEM
rules. The installed0.7.4 real exec help accepts `--timeout`. Neither current
permission metadata nor valid syntax establishes what happened in the lost
historical subprocess. No account, global dependency or CLI upgrade is needed
to implement the diagnostic revision.

Use `initial_publish_diagnostic.py` in a **new** owner closure. It retains the
same existing `client.upload`, Contents GET and exact owned `cloud_cli.py exec`
route. It adds no allocator, credentials, renewer, transport platform or daemon.
The caller must supply the already verified bounded Contents client, exact
current owner/endpoint and a new private per-publication attempt directory with
actual private permissions. Strings alone do not verify endpoint ownership.

Replace only the publisher callback in the new revision:

```python
publish=lambda path, **kwargs: diag.publish_initial(
    client, path, expected_endpoint=slot['endpoint'],
    remote_base=REMOTE, private=NEW_PRIVATE_PUBLICATION_DIR,
    audit_path=NEW_PUBLIC_AUDIT_JSON, cli_path=OUT/'cloud_cli.py',
    alias=ALIAS, project_root=ROOT, **kwargs)
```

After `result=t1.tick(...)`, call
`diag.require_sync_decision(result, NEW_T1_DECISION_JSON)` immediately, before
the existing candidate scan. Keep the real validity check and runtime probe;
never change expiry/hash to pass. Existing tick then owns its old local candidate
promotion/cache behavior. A diagnostic failure blocks supervisor dispatch and
must reach the owner's preworker save/release path, without another assign.

The new callback journals IDENTITY, CANDIDATE_UPLOAD, CANDIDATE_READBACK,
PROMOTION_CHILD and FINAL_SLOT_READBACK. Actual child stdout/stderr remain in
`NEW_PRIVATE_PUBLICATION_DIR/{child.stdout,child.stderr}`; CHILD_INTENT and
CHILD_RESULT retain process attempt details and enforce no blind replay. Full
exception text stays private in exception.txt. Public audit contains only
stage/duration/endpoint/hash/byte length/returncode/error enums. All raw captures
must be excluded from Git, source/checkpoint bundles and public
terminal archives just like the existing credential directory. Child timeout
means remote execution UNKNOWN; it never retries a kernel exec or upload.
An exclusive publication intent also rejects a second audit path reusing the
same private attempt. Preserve failed candidates/captures and the previous
slot; do not delete locks or re-run the closed R2C commands.

A successful receipt means INITIAL_SLOT_READBACK_ONLY. Worker activation,
provider probe and controller CONFIRM remain separate. B1's real kernel-free
offer/worker probe/confirm qualification proves that specific protocol. Its
offer receipt explicitly is not the old tick publisher receipt, and it requires
its worker boundary; it cannot silently qualify Smol's preworker CLI promotion.
E's direct initial upload/readback is another existing interface, with a
different initial-publication model; adopting it requires an explicit owner
revision rather than claiming it reproduces R2C.

Local qualification uses actual files and OS child processes in a clearly
labeled filesystem Contents/CLI fixture: cold input bytes, actual atomic rename,
full local readback, real child exit7, real timeout with partial private output,
no-replay intents and T1-first failure reporting. It does not qualify a remote
endpoint, Colab SDK execution or Drive probe. The optional new CPU-only initial
publication qualification belongs to the original Smol owner/public exact
scope, should contain no environment/model work, and needs actual child output,
final slot SHA, a real provider probe and exact release. No new VM was started
for this delivery.
