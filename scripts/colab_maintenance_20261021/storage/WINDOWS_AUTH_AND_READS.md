# Windows credential export and existing Drive read interface

S is the sole designated Drive credential writer. The existing Drive master is
`.runtime/drive_transport_20261021/private/token.json`, distinct from the Colab
SDK public token and each task's SDK private copy. Never interchange these.

`windows_access_export.py` is an explicitly requested export operation in native
Windows Python. It locks the existing master auth.lock with an exclusive Windows
file handle, reads that same master, binds a Requests session to the existing
Windows user loopback proxy, and refreshes at most once when needed. It changes
no global proxy/WSL/registry/environment setting, creates no listener and never
calls a login flow. Provider refresh errors retain their type chain and allowed
OAuth error enum, with full error text only in S's verified private directory.
The old shared sources remain unchanged.

Only the six explicitly assigned private access targets are allowed: mainline
canonical bootstrap and existing short/access-mx01.json, short/access-b1.json,
short/access-can.json, short/access-act_time.json and short/access-smolvla.json.
Smol's later explicit ready-time export checks the existing Smol namespace folder;
that branch is prepared, not a claim that this turn exported or qualified Smol.
Can's metadata check binds its separate existing365MB
environment, not the shared4.53GB ACT wheelhouse. No environment is downloaded.
Current user+SYSTEM private ACL must be verified before invocation and the
resulting file checked afterwards. The operation saves only access_token,
expires_at_epoch and scopes at the target, fsyncs/atomically replaces and reads it
back, then actually checks the existing environment's provider metadata using
ShortAuth. Metadata proves authentication/read access, not complete asset restore,
storage writing or a worker. A fresh valid cached master may service another
explicit request without another refresh POST or master file write. Actual
provider expiry is retained; no artificial VM lifetime is inferred from it.
`--cached-only` is optional for an explicit no-master-write request. It refuses
insufficient cached validity before any OAuth POST or master write. It is not a
restriction on S's existing authority to refresh when a new ready scope actually
requires it. Never fake a later expiry to satisfy a cache-only request.

Main R5's one actual refresh/export is MAINLINE_R5_WINDOWS_ACCESS_008.json.
MX and B1 reused that actual still-valid grant in ACCESS_009/010 with0 new OAuth
POSTs. Current exact private paths/expiry are in those immutable receipts; every
new consumer must check current file expiry, not assume an old receipt is live.
No credential content, private error capture or old access file belongs in Git,
source bundles, checkpoints or a VM except the specifically exported access-only
file. Master refresh/client secrets remain in their original local private path.

E's Windows B1 reader uses `readonly_drive.create(transport_path,
transport_sha256, access_path, session=task_plain_requests_session)`.
Use a plain bounded/routed Requests session which preserves the supplied Drive
Authorization header, not a Colab AuthorizedSession that substitutes SDK auth.
The returned facade supports original metadata(file_id),
verify_bytes(file_id, sha, max_bytes, output=None), and request('GET', url, ...).
Only existing file/list GET paths are accepted. POST and generateIds are refused
before network. It never instantiates Store or LocalAuth and never calls fcntl,
refresh, uploads or allocates. No network call occurs at construction beyond
the actual local ShortAuth schema/expiry parser.

B1_WINDOWS_READONLY_ABI_012.json binds the exact original B1 SHA779 transport,
namespace bytes and actual Windows B1 folder metadata plus existing97-byte T0
object full-SHA GET. No new probe object was created. Original
observation.provider_delivery can consume this facade with its existing128KiB
delivery/attempt/boot/exit checks. This does not qualify a full Windows control
lifecycle or change the Linux scientific worker/source bytes.

B1_CREDENTIAL_SOURCE_AUDIT_011.json records a separate read-only comparison:
the task's SDK copy and public SDK source have equal refresh/client/scope
material but different cached access/expiry. The original task log contains
ConnectTimeoutError text; the top refresh exception class was not structurally
retained. Installed SDK refresh failure sets creds=None, then attempts an
interactive flow, whose terminal EOFError is not a provider revocation response.
L's existing Windows/WSL proxy/HTTPS receipts are reused without another network
matrix. Use a noninteractive Windows consumer that preserves the original
refresh error; do not ask the user for repeated Google consent after a transport
failure. Exact new scope admission and lifecycle remain with E/L/original owners.
