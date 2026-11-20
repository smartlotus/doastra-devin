"""DoAstra Drive read access — refresh-based, no manual steps.

Uses secret DOASTRA_DRIVE_OAUTH_BUNDLE (user-scoped saved secret): JSON with
client_id, client_secret, refresh_token for OAuth client 504350426432-
sj9fji8n3fl0k68pf55evnolmk8448fi (project voltaic-tooling-512306-g1),
scope drive.readonly. Minted 2026-11-20 via operator's localhost auth-code flow.

Usage: prints a fresh access_token to stdout.
  python3.11 devin/tools/drive_token.py            # token on stdout
  TOKEN=$(python3.11 devin/tools/drive_token.py)
  curl -H "Authorization: Bearer $TOKEN" "https://www.googleapis.com/drive/v3/files/FILE_ID?alt=media&supportsAllDrives=true"
"""
import json, os, sys, urllib.parse, urllib.request

bundle = json.loads(os.environ["DOASTRA_DRIVE_OAUTH_BUNDLE"])
data = urllib.parse.urlencode({
    "client_id": bundle["client_id"],
    "client_secret": bundle["client_secret"],
    "refresh_token": bundle["refresh_token"],
    "grant_type": "refresh_token",
}).encode()
resp = json.loads(urllib.request.urlopen(
    urllib.request.Request("https://oauth2.googleapis.com/token", data=data)).read())
print(resp["access_token"])
