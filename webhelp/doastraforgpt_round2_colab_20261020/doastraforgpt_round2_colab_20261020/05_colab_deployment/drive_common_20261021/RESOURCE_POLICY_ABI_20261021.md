# Current resource policy for new minimal-loop consumers

Authority: directly read human messages `01a15ede-c5a0-7551-ac81-dd5beeb4baa3` and `01a15edf-8748-7bd3-bcbb-ec34f313eb46` in the R0 chat. Verification is in `observations/HUMAN_UNCAPPED_PARALLEL_POLICY_20261021.json`.

## Active fields

Read `observations/CLOUD_PUSH_20261021_RESOURCE_INDEX.json`:

- `budget.policy_mode`: `NO_USER_TIME_OR_CU_CAPS_PARALLEL_MINIMAL_LOOPS`.
- `new_paid_admission_policy.mode`: `ALL_READY_MINIMAL_LOOPS_PARALLEL_NO_USER_RESOURCE_CAP`.
- `budget.new_total_cap_cu` and `budget.per_line_cap_cu`: `NO_USER_CAP`.
- `deadlines.new_user_request_cutoff` and `deadlines.new_user_daily_release_deadline`: `NOT_APPLICABLE`.
- `deadlines.new_user_lease_seconds_cap`: `NO_USER_CAP`.

These are typed policy sentinels, not numbers. Never convert them to float, substitute zero, or treat null/missing as unlimited. A new consumer must explicitly support this policy mode. Old 20 CU, line shares, shared-baseline ceilings and daily cutoffs are retained in `historical_policy_epochs`; they are accounting history, not new-run admission gates.

New tickets bind the original owner, task/version/attempt, exact contract/source/input identities and the consumer's requested status. Ticket fields representing a user CU or wall-time ceiling use `NO_USER_CAP`; a user request/day cutoff uses `NOT_APPLICABLE`. The exact field names/status are agreed with the actual frozen consumer ABI. An old numeric-cap consumer is not compatible until its new, unrun version handles these fields explicitly.

The workload remains finite: three reference optimizer updates, save step two, terminate the reference process, restore in a new process on the same VM, and replay step three. Total optimizer updates are four. Count real forwards according to the model's accumulation plan: four ACT microbatches per update can require sixteen training forwards. Do not reuse Smol's four-forward ceiling for ACT.

## Actual remaining constraints

Check actual account balance and provider hardware quota. Do not buy compute or change the account plan/model permissions. Do not reserve empty runtimes. Each attempt has one owner, one writer and durable assignment identity; a single-attempt allocation claim is duplicate protection, not a project-wide VM-count limit. Preserve closed attempts and their costs; do not replay them.

Release the exact owned endpoint on completion or a declared failure, after the contract's save procedure. Respect a genuine provider runtime limit if it is exposed. Preserve real credential expiry and transport error handling. Request timeouts are transport bounds, not a fabricated user lease or evidence that a remote worker died. Missing provider lease information must not become zero or an invented deadline.

## Installed SDK lease information

The installed `colab_cli.client.Assignment` model exposes `endpoint` and `runtime_proxy_info` only. `RuntimeProxyInfo` exposes `token`, `token_expires_in_seconds` (JSON alias `tokenExpiresInSeconds`) and `url`. Its `expires_at()` returns the response-receipt time plus that **proxy token** TTL.

This is not the VM's lease expiry. The installed SDK does not expose a VM lease-expiry field in this model. Record `NOT_EXPOSED_BY_INSTALLED_SDK`; do not relabel proxy expiry as the VM hard deadline. This finding does not assert that an uninspected underlying service response has no additional fields.

Keep a separate record of Drive access-token expiry. Neither credential expiry is evidence that the VM was released. Same-runtime credential/proxy refresh must bind the recorded Notebook UUID and endpoint; do not call `new` or a second `assign` as a refresh operation.

## Existing allocation and transfer interfaces

Use the installed official SDK through each owner's task-local adapter and private session store. The public `cli/Colab_Round2.ps1` write controls remain bound to the old released T4 and must not allocate a new task.

Persist Notebook UUID and intent before the single `Client.assign`; privately close/fsync the complete returned SDK model before alias storage. On ambiguous response, use only the same UUID's authenticated GET or the original captured response. Keep real guard PID/creation/boot identity, private storage protection and exact-endpoint release. `drive_common_20261021/allocation_transaction.py` provides only a short allocation mutex, not a full allocator or reconciler. Existing B1/Can adapters have CPU-specific assumptions; do not relabel them as a GPU adapter without adapting and verifying the actual new call path.

The fixed Drive transport supports access-only export, immutable upload/get and full SHA readback. Master refresh/client-secret files remain local and private. A new VM verifies its own provider probe and downloads pinned environment/inputs with full byte count and SHA; metadata alone is not content verification. The minimal loop uses same-VM local checkpoint reload and final provider persistence, without adding cross-VM or periodic-renewal qualification experiments.
