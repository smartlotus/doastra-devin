# Persistent Drive CLI — new transport, not yet provider-qualified

Actual T0 qualification passed2026-10-21T07:08:28Z: real Desktop login, separate
process refresh/API access,97-byte immutable upload/provider byte+SHA readback,
and the existing34MB environment's complete provider hash stream. See
`qualification/t0_20261021_a1/T0_RESULT.json` for exact source pins and limits.
Fresh-VM restore, complete training recovery and cloud self-release remain
unverified. No VM was allocated by T0. Existing Colab OAuth/session files are
untouched; the new Drive credential is in a separate local private directory.

## First setup

The separate setup owner creates one Google Cloud project and enables Drive API,
then configures Google Auth Platform and a **Desktop app** client. Save the original
downloaded `installed` JSON at
`C:/Users/28389/Desktop/doastraforgpt/.runtime/drive_transport_20261021/private/client_secret.json`.
Do not paste its contents into chat or commit it.

Requested scopes: `drive.readonly` for exact existing project inputs, and
`drive.file` for objects created by this app. This does not request full-Drive write
or Docs access. Each line gets a new app-created folder; old data is not moved.

External+Testing with Drive scopes can have seven-day refresh credentials. The
CLI requires a declared mode and reports this limitation. The declaration does
not verify the console state. Production/internal also does not promise tokens
cannot be revoked or expire. First provider consent cannot be automated away.

```powershell
# Run from the project root. The URI is displayed; the browser is never opened.
& './webhelp/doastraforgpt_round2_colab_20261020/doastraforgpt_round2_colab_20261020/05_colab_deployment/drive_transport_20261021/Drive_Transport.ps1' login --client-json './.runtime/drive_transport_20261021/private/client_secret.json' --consent-mode testing
```

After login, `status --refresh` uses the saved refresh credential, without a new
consent request, and actually calls Drive API. Missing/expired/revoked access is
reported rather than silently opening a new login. The initial login has a
300-second whole-command bound; rerun only after reviewing its real outcome.

## Transfer interface

Use the same PowerShell entry with these arguments:

- `namespace --line b1`: create/reconcile one application-owned folder; supported
  lines are mainline, b1, b2, can and smolvla.
- `resolve --drive-path MyDrive/doastra_round2/<exact-object-path> --sha256 <frozen-hash> --expected-bytes <frozen-size>`:
  read-only traversal to a unique stable Drive file ID. Missing, duplicate or
  truncated matches are refused. This binds path/size and an available provider
  checksum; it is explicitly NOT full content readback. The VM must use `get`
  with the frozen SHA/size before restoring existing environment/input archives.
- `export-namespace --line b1 --output <new-small-manifest>` on the local machine,
  then `--short-token <access-file> import-namespace --line b1 --manifest <manifest> --sha256 <manifest-hash>`
  on the VM. This verifies the manifest hash, expected line and actual provider
  folder metadata, then binds the existing parent ID in `Store(api,private=...)`.
  It never creates a second folder. An unbound short-token VM is refused rather
  than silently creating a fresh namespace. Keep the non-secret manifest/hash
  with the new run's frozen source and transfer the access token separately.
- `put --line b1 --generation <immutable-ID> --source <closed-file> --sha256 <frozen-hash> --max-bytes <positive-cap>`:
  resumable8MiB chunks, stable generated Drive file ID, private session journal,
  provider metadata and a complete independent API byte/SHA256 readback. Only
  then return a COMMITTED receipt. Keep that small receipt with the original run.
- `get --file-id <exact-ID> --sha256 <frozen-hash> --max-bytes <cap> --output <new-project-file>`:
  refuses overwrite and verifies downloaded bytes. Local downloads are capped
  at256MiB; large environment/data/model restores belong on a VM.
- `export-token --line b1 --min-valid-seconds 2820`: save an expiring access-only JSON in the local private
  directory. It refreshes if needed and refuses actual lifetime below the chosen
  bound (allowed120..3500seconds). It contains no refresh token or client secret. Upload it through the
  original owner's private control path, exclude it from packages/logs and give
  the VM client `--short-token <private-file>` before the subcommand. The source
  can be copied alone and imported on a VM without Google OAuth libraries.
- Global `--max-seconds <1..3600>` goes before the subcommand. The Linux command
  alarm also bounds slow network reads. Interrupted writes keep their journal;
  resume queries the same session before sending another chunk. An ambiguous
  session-initialization has no blind POST retry.

There is deliberately no delete/sync/purge or old-object update command. All
completed generations are retained. Reusing a generation with different bytes
is rejected. Provider-side readback is not full training deserialization or
fresh-VM recovery; those are separate actual gates.

## Credentials and independence

The Windows entry restricts the task-private directory ACL to the current user,
SYSTEM and Administrators. WSL files use0600; secrets are not encrypted at rest
by this module. The user/host still controls account access. Only one local
refresh writer runs at once; each upload generation has its own lock.

Access-only tokens still have the granted account scopes; they are **not**
Google-enforced per-folder credentials. Namespace checks provide client-level
isolation. The original controller must renew short credentials before expiry
for longer runs. `controller_access.tick()` now supplies event-driven renewal,
publication-readback and checkpoint backpressure hooks for the existing owner
controller; see `CONTROLLER_INTEGRATION.md`. No separate continuous renewal
supervisor is introduced, and actual VM publisher integration is not yet proven. Failure
to refresh stops transport and must trigger the existing checkpoint backpressure.
Local Windows/WSL/network is still needed for current owner deadline/release
controls. No claim of unattended cloud self-release is added.

## Official sources

- [Create Desktop credentials](https://developers.google.com/workspace/guides/create-credentials#desktop-app)
- [Installed-app OAuth and refresh](https://developers.google.com/identity/protocols/oauth2/native-app)
- [Refresh expiration](https://developers.google.com/identity/protocols/oauth2#expiration)
- [Drive scopes](https://developers.google.com/workspace/drive/api/guides/api-specific-auth)
- [Resumable uploads](https://developers.google.com/workspace/drive/api/guides/manage-uploads)
- [Rclone Drive](https://rclone.org/drive/): shared client is retiring during2026;
  this delivery uses the self-owned client and existing Google libraries instead.
