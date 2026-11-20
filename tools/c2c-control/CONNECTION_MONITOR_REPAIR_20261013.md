# Public connection monitor repair — 2026-10-13

## Evidence

The old tray GUI reported connection refused and repeatedly restarted the named tunnel about every 140 seconds. Meanwhile, a fresh PowerShell HTTPS request returned 200, a fresh instance of the existing EXE passed all five connection checks, and doforastra workspace_info succeeded. The bridge and the fixed hostname were functional.

WinHTTP reported a local proxy at 127.0.0.1:7897 with no corresponding listener. The user's current Internet Settings had ProxyEnable=0. A persistent HttpClient in the old GUI can retain an earlier proxy decision. Cached proxy state is the supported explanation for the contrast between the old process and fresh tests; the exact destination used by the old failed socket was not independently captured.

## Fix

ConnectionHttp creates a direct HTTPS client for the controller's own fixed public endpoint. It does not consult system proxy settings, uses a 10-second connect timeout, and bounds pooled connection lifetime to 60 seconds and idle time to 30 seconds. Certificate validation remains enabled and Windows network routing still applies. The GUI's health, metadata and MCP protection checks all use this client. Global VPN, proxy and firewall settings are unchanged.

The revised EXE was published and installed at tools/c2c-control/dist/C2CControl.exe. The previous EXE is retained locally as C2CControl.previous.exe. Only the old GUI process was stopped; the authenticated bridge was left running. The desktop shortcut is unchanged.

## Verification and handoff

- dotnet publish succeeded.
- The existing 21 recovery checks passed.
- The new HTTP handler configuration check passed.
- A real public health request with HTTPS_PROXY set to an unavailable localhost port in the isolated test process passed and returned the correct workspace identity. The environment value was restored in finally.
- Windows displayed Open File — Security Warning during GUI launch. At this checkpoint the updated tray UI is waiting for the user to press Run. The agent must not dismiss or bypass the security warning. No claim of completed tray acceptance is made until that action and the new UI verification succeed.

The bridge remains online during this user action. This change addresses the misleading desktop monitor failures; it does not establish uninterrupted availability across arbitrary future networks or two months of service.
