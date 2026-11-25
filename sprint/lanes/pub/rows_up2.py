#!/usr/bin/env python3
"""Background uploader (Vultr): push finished rows/traj files to Drive, once.

Usage: rows_up2.py DIR:FOLDER_ID [DIR:FOLDER_ID ...]
Uploads *.jsonl.gz and *.npz files appearing in each DIR to the matching Drive
folder, refreshing the OAuth access token from COLAB_TOK_JSON every 40 min.
"""
import json
import os
import socket
import sys
import time
import urllib.parse
import urllib.request

socket.setdefaulttimeout(120)

PAIRS = [(a, b) for spec in sys.argv[1:] for a, b in [spec.rsplit(":", 1)]]
_tok = {"at": None, "ts": 0.0}


def access_token():
    if time.time() - _tok["ts"] < 2400 and _tok["at"]:
        return _tok["at"]
    tok = json.loads(os.environ["COLAB_TOK_JSON"])
    d = urllib.parse.urlencode({
        "client_id": tok["client_id"],
        "client_secret": tok["client_secret"],
        "refresh_token": tok["refresh_token"],
        "grant_type": "refresh_token"}).encode()
    _tok["at"] = json.load(urllib.request.urlopen(
        "https://oauth2.googleapis.com/token", d))["access_token"]
    _tok["ts"] = time.time()
    return _tok["at"]


def upload(path, parent):
    name = os.path.basename(path)
    boundary = "x" * 32
    meta = json.dumps({"name": name, "parents": [parent]}).encode()
    body = ((f"--{boundary}\r\nContent-Type: application/json\r\n\r\n").encode()
            + meta
            + (f"\r\n--{boundary}\r\nContent-Type: application/octet-stream\r\n\r\n").encode()
            + open(path, "rb").read() + f"\r\n--{boundary}--\r\n".encode())
    req = urllib.request.Request(
        "https://www.googleapis.com/upload/drive/v3/files?uploadType=multipart&fields=id",
        data=body, method="POST",
        headers={"Authorization": f"Bearer {access_token()}",
                 "Content-Type": f"multipart/related; boundary={boundary}"})
    return json.load(urllib.request.urlopen(req))["id"]


seen = set()
end = time.time() + 30 * 3600
while time.time() < end:
    for d, parent in PAIRS:
        if not os.path.isdir(d):
            continue
        for fn in sorted(os.listdir(d)):
            if not (fn.endswith(".jsonl.gz") or fn.endswith(".npz")):
                continue
            key = (d, fn)
            if key in seen:
                continue
            p = os.path.join(d, fn)
            try:
                fid = upload(p, parent)
                seen.add(key)
                print("uploaded", fn, fid, flush=True)
            except Exception as e:
                print("upload fail", fn, e, flush=True)
    if all(os.path.exists(os.path.join(d, ".ALLDONE")) for d, _ in PAIRS):
        if all(len([f for f in os.listdir(d) if f.endswith((".jsonl.gz", ".npz"))])
               <= len([k for k in seen if k[0] == d]) for d, _ in PAIRS):
            break
    time.sleep(60)
