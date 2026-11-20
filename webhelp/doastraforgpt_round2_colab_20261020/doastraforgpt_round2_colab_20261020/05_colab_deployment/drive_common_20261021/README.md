# Shared Drive tools: verified scope and remaining limits

This directory contains a process-local adapter and a bounded provider probe. It is a code delivery, not an executable resource grant. Original owners retain their runtime controls, frozen contracts and release guards.

## Verified results

- `mount_compat.py` makes the remote Drive timeout explicit and checks that authorization, propagation, execution margin and release fit within the remaining lease. It restores the original CLI functions on exit. It preserves the existing account, scopes and consent flow; it does not open a browser or acknowledge consent.
- Credential traces contain only stage, elapsed time, HTTP status or exception class. Exact official inventory URL equality is required; current `prod.r.colab.dev` origins are supported. The caller must still verify the inventory's freshness and endpoint ownership.
- `test_shared_drive.py` passed 10 offline checks. No actual mount using this adapter, native simulation or training was performed by this delivery. HTTP400 root cause remains UNKNOWN.
- `STORAGE_ADMISSION.json` binds Can's actual 52-byte Drive write/readback, G2 archive and fresh-VM environment restore. It does not prove universal new-VM mounting, independent-provider checkpoint readback or full training recovery. Every new VM needs its own small write/readback before heavy work. Can's MuJoCo3.6.0 environment is not B1/mainline3.3.7 qualification.
- `provider_probe.py` used existing `drive.file` scope. The actual read-only request returned HTTP403 SERVICE_DISABLED/accessNotConfigured. No write, scope change or VM allocation occurred. This alternative is unavailable, not a storage PASS.

## Owner integration

Use `timing_plan(...)` with explicit positive bounds, then `isolated_adapter(automation, plan, trace, monotonic)` in a NEW owner-controlled CLI process. Keep the original owner's outer lease/release controller. This context manager does not make stalled network I/O interruptible and does not provide an unattended remote release supervisor.

Do not modify installed site-packages or attach diagnostics to another owner's busy kernel. Do not retry old UNKNOWN native units or reinterpret engineering tests as scientific admission. User's CLI-only rule is preserved; actual provider consent may still require the human.

## Host-policy block

**Update 2026-10-21 13:50+08:** The human directly reported approval of this one operation in the original B1 chat. One subsequent normal `exec_command` succeeded and ticket/index readback passed. `HOST_POLICY_RESOLUTION.json` binds the original block hash, call and human reply. The original block remains unchanged. B1's ticket allows one CPU,2700seconds,0.4CU,root944000 only; its fresh allocation-request window expires14:00:03+08. It is not a grant for other owners or a statement that a VM/native worker has started. The original rejection's cause remains UNKNOWN.

A command intended to write a B1 launch admission record and update related metadata was rejected before execution with `blocked by policy`. No specific reason was returned. The attempted grant was not written. `HOST_POLICY_BLOCK.json` records the known target and proposed fields as NON_EXECUTABLE evidence; it must not be consumed as admission. No equivalent write or rental is retried through another tool. Normal reentry requires the host restriction to be resolved, then the original reviewed action and fresh resource/budget checks. The existing human20CU authority is preserved; this is not a request to approve the same budget again.

## Source references

Installed `google-colab-cli0.7.4` has a 600-second outer interactive automation constant and emits `drive.mount(path)` without explicit `timeout_ms`. This timing mismatch does not establish the cause of HTTP400.

- [Official automation source](https://github.com/googlecolab/google-colab-cli/blob/main/src/colab_cli/commands/automation.py)
- [Official issue103](https://github.com/googlecolab/google-colab-cli/issues/103): the original authuser explanation was corrected. Do not implement an authuser override or repeatedly ask this user to switch accounts; the chosen CLI account was already verified.

The source audit, verification and backup receipt cover code only. Credentials, OAuth URLs, environment archives, raw arrays and model weights are excluded.
