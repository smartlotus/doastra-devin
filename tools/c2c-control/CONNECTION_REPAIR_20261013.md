# Connection repair — 2026-10-13

## Observed fault

The local authenticated bridge was healthy, but its named Cloudflare tunnel timed out. The fixed public health URL returned HTTP 530. With HZVPN active, both default QUIC and explicit HTTP/2 failed; the HTTP/2 log contained TLS handshake EOF errors. Cloudflare API HTTPS remained reachable. This was a transport failure, not evidence of expired ChatGPT pairing.

A controlled HTTP/2 test binding only the cloudflared process to the physical Wi-Fi IPv4 address established four Cloudflare connections and restored public health to HTTP 200. The doforastra workspace_info tool then returned workspace 422414d348a0. The contrast identifies the default network path as the failing path in this environment; it does not prove a general defect in every HZVPN node.

## Delivered change

- The shared lifecycle helper defaults to HTTP/2 and discovers a connected physical IPv4 adapter with a gateway. Virtual VPN adapters are excluded; physical candidates are ranked by interface metric then interface index. Explicit process environment overrides are respected.
- Adapter discovery happens on each controller recovery invocation; no Wi-Fi IP is hardcoded. A private local receipt binds transport settings to the daemon PID and start time. During recovery, a mismatched launch environment triggers authenticated shutdown and restart of this workspace only. Healthy connections are reused.
- Released or replaced recovery locks during owner inspection are retried instead of raising ENOENT.
- Ownership inspection reads owner start time through Get-Process and TCP ownership through netstat, including IPv4 and IPv6. Exact Node command identity still comes from CIM; failures remain unknown rather than permitting an unsafe duplicate launch.
- Both changed helpers were atomically deployed to the existing dist directory. The already-running GUI invokes these helpers per operation; no EXE rebuild or new shortcut was required. The desktop shortcut still targets dist/C2CControl.exe with --keep and its embedded icon.

No global Windows route, VPN setting, firewall rule, TLS certificate validation, Cloudflare DNS binding, endpoint or account authorization was replaced. Research workers and experiment state were outside the repair scope.

## Verification

- 28 Node regression checks passed, including adapter selection, transport receipt identity, lock release races, existing PID ownership and state migration cases.
- The pre-fix cold-cycle attempt failed because the old ownership inspection took 34.88 seconds, exceeding its 12-second limit. After the inspection change, a real owner/listener check returned the same bridge PID in 6.47 seconds.
- All seven real lifecycle checks passed: authenticated stop, stale reused-PID recovery, concurrent startup with one owner, tunnel reconnect preserving the bridge, cold restart, public health, and byte-identical authorization/endpoint records.
- The temporary diagnostic tunnel was shut down. The managed bridge independently established the fixed tunnel and passed public health. doforastra workspace_info succeeded again after the cold cycle.

## Usage and limits

Open the existing desktop Codex ChatGPT Control shortcut. Leave its tray process running and the computer awake. This repair requires no new pairing code. The fixed URL is https://c2c-doastraforgpt.doforastra.cc.cd/mcp.

This verifies the current HZVPN/Wi-Fi environment and actual stop/start recovery. It does not establish two-month uninterrupted availability, a Windows reboot test, behavior on every VPN node, or reachability from every future physical network. If the physical uplink blocks Cloudflare 7844 as well, changing networks is still necessary. The existing bounded backoff keeps retrying; it cannot make an unreachable provider reachable.

Code checkpoint backup is authorized by the project's existing versioning instructions. Credentials, transport receipts, private runtime files and logs are excluded from the code checkpoint.
