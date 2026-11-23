#!/usr/bin/env python3
"""Background uploader: push each finished rows/*.jsonl.gz to Drive, once."""
import json, os, socket, sys, time, urllib.request
socket.setdefaulttimeout(120)
ROWS, PARENT = sys.argv[1], sys.argv[2]
tok = os.environ["ACCESS_TOKEN"]
seen = set()
def upload(path):
    name = os.path.basename(path)
    boundary = "x" * 32
    meta = json.dumps({"name": name, "parents": [PARENT]}).encode()
    body = (f"--{boundary}\r\nContent-Type: application/json\r\n\r\n").encode() + meta +         (f"\r\n--{boundary}\r\nContent-Type: application/gzip\r\n\r\n").encode() +         open(path, "rb").read() + f"\r\n--{boundary}--\r\n".encode()
    req = urllib.request.Request(
        "https://www.googleapis.com/upload/drive/v3/files?uploadType=multipart&fields=id",
        data=body, method="POST",
        headers={"Authorization": f"Bearer {tok}",
                 "Content-Type": f"multipart/related; boundary={boundary}"})
    return json.load(urllib.request.urlopen(req))["id"]
end = time.time() + 30 * 3600
while time.time() < end:
    for fn in sorted(os.listdir(ROWS)):
        if fn.endswith(".jsonl.gz") and fn not in seen:
            p = os.path.join(ROWS, fn)
            try:
                fid = upload(p); seen.add(fn); print("uploaded", fn, fid, flush=True)
            except Exception as e:
                print("upload fail", fn, e, flush=True)
    if os.path.exists(os.path.join(ROWS, ".ALLDONE")):
        n = len([f for f in os.listdir(ROWS) if f.endswith(".gz")])
        if n == len(seen):
            break
    time.sleep(60)
