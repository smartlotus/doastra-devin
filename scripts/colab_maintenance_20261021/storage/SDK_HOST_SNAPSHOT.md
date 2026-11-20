# Exact B1 host-only SDK snapshot, separate from Drive access

R0 explicitly authorized one precise task-private SDK snapshot after B1's new
human request to retry account authorization.051 is the actual result;054 is
the handoff index. This is not a new B1 launch or permission to reopen004.

Current E factory calls Credentials.from_authorized_user_info and therefore
requires the original authorized-user grant fields in addition to a nonempty
token and correctly encoded UTC-Z expiry. L's actual google-auth2.48.0 ABI test
proved the225second early-refresh threshold, conservative subsecond truncation,
and that expires_at_epoch alone is not the SDK expiry field. Drive three-field
ShortAuth is a different credential protocol and cannot replace SDK account auth.

S used the original existing public SDK source, read-only, through the exact
existing E Windows account factory/route. That live AuthorizedSession performed
one necessary refresh HTTP200 and two actual account GETs. S took the **live
credentials.to_json()** result, not the old source's cached token/expiry. Original
client/scope/refresh material was verified unchanged. The new1005-byte immutable
authorized-user JSON was written once with xb+fsync/full readback to a newly
protected S-private host directory; actual file ACL is current user+SYSTEM only.
Original source SHA stayed unchanged. No source/master/scopes/TLS/proxy setting
or account-selection change was made, and no login or VM operation occurred.

This minimal existing-factory-compatible shape intentionally includes original
refresh/client fields **only in the private host snapshot**. It is not claimed
to be an access-only overlay. It must never be uploaded to a VM, copied into a
science/source bundle, committed to Git or exposed in chat/logs. New B1 binding
changes only sdk_credential_path to this precise host source; access_path still
points to the independent three-field Drive access snapshot which may go to VM.
The receipt contains only path/size/hash/actual expiry/counters, never values.

S actually reloaded the new file through the same E factory. An offline actual
before_request and an actual account GET both avoided a cold OAuth refresh;
the new session's refresh request callback counted0. Production retains original
E OAuthEvidenceLiveV4 refresh/account send diagnostics for expiry,401 and
Contents/Runtime TLS. A private snapshot reduces avoidable initial refresh; it
does not repair network root causes or guarantee later requests. Before new
admission, check nonempty token and real expiry margin exceeding225seconds plus
the guard/validation/deployment requirement. Do not fake a later expiry or
interpret max_refresh_attempts0 as disabling before_request refresh.

An optional future more restrictive SDK-kind access-only overlay would require
a separately validated E loader: read original grant source only locally, merge
only token and expiry from an identity-bound SDK overlay in memory, then use the
same parser. That is not051 and must not silently replace the frozen factory.
No generic credential service, daemon, database or repeated multi-chat refresh
was introduced. S remains the single snapshot writer; original E/B1/public
retain source freeze, exact new ticket, run and lifecycle control.
