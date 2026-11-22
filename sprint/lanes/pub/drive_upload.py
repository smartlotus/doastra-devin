#!/usr/bin/env python3
"""Upload a P4 checkpoint dir to Drive (runs on the Colab runtime).

Usage: ACCESS_TOKEN=... python3 drive_upload.py --ckpt /content/pub/ckpt/CTRL_0 \
          --parent <folder_id> --name CTRL_0
Creates subfolder <parent>/<name>/, uploads every file in it (model/*.safetensors
via resumable upload), prints {"name", "folder_id", "files": [{name,id,bytes}]}.
"""
from __future__ import annotations

import argparse
import json
import os
import urllib.parse
import urllib.request


def api(tok, method, url, body=None, ctype="application/json"):
    req = urllib.request.Request(
        url, data=(json.dumps(body).encode() if body is not None else None),
        method=method,
        headers={"Authorization": f"Bearer {tok}", "Content-Type": ctype})
    return json.loads(urllib.request.urlopen(req).read())


def upload_resumable(tok, path, name, parent):
    meta = {"name": name, "parents": [parent]}
    init = urllib.request.Request(
        "https://www.googleapis.com/upload/drive/v3/files"
        "?uploadType=resumable&fields=id",
        data=json.dumps(meta).encode(), method="POST",
        headers={"Authorization": f"Bearer {tok}",
                 "Content-Type": "application/json",
                 "X-Upload-Content-Type": "application/octet-stream"})
    url = urllib.request.urlopen(init).headers["Location"]
    data = open(path, "rb").read()
    req = urllib.request.Request(url, data=data, method="PUT",
                                 headers={"Content-Type":
                                          "application/octet-stream"})
    return json.loads(urllib.request.urlopen(req).read())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--parent", required=True)
    p.add_argument("--name", required=True)
    a = p.parse_args()
    tok = os.environ["ACCESS_TOKEN"]
    sub = api(tok, "POST",
              "https://www.googleapis.com/drive/v3/files?fields=id",
              {"name": a.name,
               "mimeType": "application/vnd.google-apps.folder",
               "parents": [a.parent]})
    files = []
    for root, _, names in os.walk(a.ckpt):
        for n in sorted(names):
            fp = os.path.join(root, n)
            rel = os.path.relpath(fp, a.ckpt).replace(os.sep, "__")
            r = upload_resumable(tok, fp, rel, sub["id"])
            files.append({"name": rel, "id": r["id"],
                          "bytes": os.path.getsize(fp)})
            print("up", rel, r["id"], flush=True)
    print(json.dumps({"name": a.name, "folder_id": sub["id"],
                      "files": files}))


if __name__ == "__main__":
    main()
