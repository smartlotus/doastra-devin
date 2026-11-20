"""Read only the listed private Drive object metadata by stable ID."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import HTTPRedirectHandler, Request, build_opener

HERE = Path(__file__).resolve().parent
API = "https://www.googleapis.com/drive/v3/files/"
TOKEN_NAME = "DOASTRA_DRIVE_READ_ACCESS_TOKEN"
METADATA_FIELDS = "id,name,parents,size,sha256Checksum,appProperties,trashed,mimeType,shared"
METADATA_LIMIT = 16 * 1024
SMALL_LIMIT = 64 * 1024


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def fetch(file_id, query, token, max_bytes):
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,160}", file_id):
        raise ValueError("Invalid Drive object ID")
    request = Request(API + file_id + "?" + urlencode(query),
                      headers={"Authorization": "Bearer " + token,
                               "Accept-Encoding": "identity"}, method="GET")
    with build_opener(NoRedirect).open(request, timeout=12) as response:
        data = response.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise ValueError("Response exceeded byte bound")
    return data


def check(entry, token, *, folder=False, small=False):
    result = {"label": entry.get("label", entry.get("name", "")), "file_id": entry["file_id"]}
    try:
        data = json.loads(fetch(entry["file_id"], {"fields": METADATA_FIELDS,
                                                 "supportsAllDrives": "true"}, token, METADATA_LIMIT))
        if data["id"] != entry["file_id"] or data.get("trashed") is not False:
            raise ValueError("Drive object identity or trash state differs")
        if entry.get("name") and data.get("name") != entry["name"]:
            raise ValueError("Drive object name differs")
        if entry.get("parent_id") and entry["parent_id"] not in data.get("parents", []):
            raise ValueError("Parent folder differs")
        if "shared" in entry and data.get("shared") is not entry["shared"]:
            raise ValueError("Drive object sharing state differs")
        if folder:
            if data.get("mimeType") != "application/vnd.google-apps.folder":
                raise ValueError("Drive object is not a folder")
            return result | {"status": "FOLDER_METADATA_PASS"}
        if int(data["size"]) != entry["bytes"]:
            raise ValueError("Drive object byte count differs")
        sha256 = data.get("sha256Checksum") or data.get("appProperties", {}).get("sha256")
        if sha256 and sha256 != entry.get("sha256") and entry.get("sha256") is not None:
            raise ValueError("Drive metadata digest differs")
        result.update(status="METADATA_PASS", bytes=entry["bytes"],
                      digest_in_live_metadata=bool(sha256), recorded_parent_checked=bool(entry.get("parent_id")))
        if "shared" in entry:
            result["shared"] = data["shared"]
        if small:
            if entry["bytes"] > SMALL_LIMIT:
                raise ValueError("Small readback exceeds 64 KiB")
            media = fetch(entry["file_id"], {"alt": "media", "supportsAllDrives": "true"}, token, entry["bytes"])
            if len(media) != entry["bytes"]:
                raise ValueError("Provider byte count differs")
            expected = entry.get("sha256") or sha256
            if expected is not None and hashlib.sha256(media).hexdigest() != expected:
                raise ValueError("Provider SHA-256 differs")
            result["status"] = "SMALL_FULL_BYTE_SHA256_PASS" if expected is not None else "SMALL_BYTE_SIZE_PASS"
        return result
    except HTTPError as exc:
        return result | {"status": "PROVIDER_READ_FAILED", "http_status": exc.code}
    except (URLError, TimeoutError, KeyError, ValueError) as exc:
        detail = str(exc) if type(exc) is ValueError else type(exc).__name__
        return result | {"status": "PROVIDER_READ_FAILED", "reason": detail}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", choices=("a", "b", "act", "recovery"))
    parser.add_argument("--file-id")
    parser.add_argument("--check-folders", action="store_true")
    parser.add_argument("--small-readback", action="store_true", help="Read one object with a pinned size up to 64 KiB")
    args = parser.parse_args()
    if args.small_readback and (args.file_id is None or args.check_folders):
        parser.error("Small readback requires one --file-id")
    token = os.environ.get(TOKEN_NAME)
    if not token:
        parser.exit(2, f"Supply a fresh readonly access token via the protected {TOKEN_NAME} environment.\n")
    index = json.loads((HERE / "DRIVE_INDEX.json").read_bytes())
    entries = [item for item in index["files"]
               if (args.group is None or item["group"] == args.group)
               and (args.file_id is None or item["file_id"] == args.file_id)]
    if args.file_id and not entries:
        parser.error("File ID is absent from the selected index")
    if args.small_readback and entries[0]["bytes"] > SMALL_LIMIT:
        parser.error("Selected object exceeds 64 KiB limit")
    results = [check(item, token, small=args.small_readback) for item in entries]
    if args.check_folders:
        results += [check(item, token, folder=True) for item in index["known_folders"]]
    print(json.dumps(results, indent=2))
    return int(any(item["status"] == "PROVIDER_READ_FAILED" for item in results))


if __name__ == "__main__":
    raise SystemExit(main())

