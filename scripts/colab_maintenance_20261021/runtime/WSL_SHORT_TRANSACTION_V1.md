# Windows caller, original Linux allocation transaction

This is one local lock bridge for E-WIN-B1-CONSUMER-01. It reuses the original
public Linux `allocation_transaction` with its existing `fcntl` backend. It
does not introduce a Windows lock, a daemon, account client, resource ticket or
scientific dispatcher. Production use still requires public's exact binding of
the original module/default lock and the original owner's fresh admission.

```python
from scripts.colab_maintenance_20261021.runtime.wsl_short_transaction_v1 import ShortTransaction

with ShortTransaction(
    owner_thread=original_owner,
    task_id=exact_task,
    module_path=original_public_allocation_module,
    module_sha256='4a1f4758d430fbe8afefc09ff39e3e95d367340d31dc227eed8f5d4a9ce58ed0',
    timeout_seconds=30,
) as held:
    held.assert_held()
    # Original owner's fresh account checks -> persistent UUID intent ->
    # one assign -> complete private response -> binding -> alias.
    # Any uncertain result reconciles this same UUID; never re-POST.
    ...
# held.receipt records helper return and confirmed release separately.
```

The original module path is
`webhelp/doastraforgpt_round2_colab_20261020/doastraforgpt_round2_colab_20261020/05_colab_deployment/drive_common_20261021/allocation_transaction.py`.
Both Windows and the Linux helper verify its exact byte SHA. Omitting
`_test_lock_path` uses the original `.runtime/colab_account_allocation.lock`;
that is the production path public must approve. Test overrides are only the
original function's existing isolated test seam, not a production substitute.

The Windows context starts one bounded WSL local helper through the existing
venv. READY is printed only after entering the original with-context. The
helper then waits on this parent's stdin while holding the flock. PING/PONG
with a fresh nonce proves the same original context is still held; caller
identity is the current Windows PID and creation epoch. RELEASE or stdin EOF
leaves the original context. Normal helper exit 0 confirms that cleanup path.
No WSL HTTPS, credential, proxy or scientific compute is involved.

Keep only fresh quota/intent/assignment/capture/binding/reconciliation inside
this short context. Check `held.assert_held()` before the paid POST boundary,
and do not use a saved READY after context exit. Do not hold this lock during
environment deployment, training, long uploads, or observation. It serializes
account transactions, not independent VM compute or a fixed number of servers.

Acquisition/startup/response/release waits are bounded local operations, not
user wall/CU caps. If the helper fails or release is not confirmed, the bridge
does not restart WSL, delete a lock or claim it released. Public must reconcile
the original Linux holder identity. A helper that dies during an in-flight
POST cannot promise exactly-once provider behavior: preserve the prewritten
UUID and original UNKNOWN result, then use the same-UUID read path. The normal
context and liveness probe are not an atomic guarantee across OS/network loss.

## Actual zero-cloud validation

`reports/colab_maintenance_20261021/runtime/WSL_SHORT_TRANSACTION_V1_VERIFICATION_1792625954615139700.json`
records actual Windows→WSL process execution and the unchanged original public
function. The Windows context held an isolated `.runtime/...test...lock` file;
an independent original WSL caller using that same file timed out. After normal
release, that original caller acquired it. A real Windows owner then exited
without `__exit__`; stdin EOF released its isolated lock and the original WSL
caller acquired it. A wrong original-module hash was refused before launch.

No account request, VM, production default-lock use, global setting or WSL
service restart was performed. Test lock files are retained, not deleted or
treated as stale production locks. The first test fixture had a string-
substitution bug affecting the word BLOCKED; its first local directory remains.
The fixture was corrected to construct and compile explicit Python before
invocation. Production lock IO was not mocked.

Public reviewed the original Linux module before this boundary test and remains
the sole owner of the production gate/ticket integration. This local result
must be bound by that owner; it is not itself permission to allocate a VM.
