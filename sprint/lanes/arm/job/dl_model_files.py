"""Fetch the registered 7-file lerobot final_model from Drive into `final`.

Used by s1_job.py when INPUTS/final_model was not staged. Reads the uploaded
colab token (drive.readonly scope) at `token_path`, downloads each pinned
file id with HTTP Range resume, and verifies sha256 against the registered
manifest values recorded in reports/S1.md.
"""
import hashlib, json, pathlib, socket, time
import urllib.parse, urllib.request

FILES = {
    "train_state.json": ("1UnWuuCWDunhiWL-X28DACJR8P-QDTdBk", 62, "af9d65280a39148468f4c4cb9aefa6885576bb90962ddd34054da67cdd1d98c9"),
    "policy_postprocessor.json": ("1V13X9WDmRZaljrl4Lr5o_aNPbJEFq5Ac", 691, "5cea7e62c52e876b2ea19d9ffc94204f8edcb20fdae774d17d013b6a1b0014fd"),
    "policy_postprocessor_step_0_unnormalizer_processor.safetensors": ("1jKR6dMtmn5j_lVj3e2-4mVdpvnz2_H7Z", 7404, "376294edbb1b9ff15a1a18002fb9bdf40f672e3819abec6d75e0408fb709f6e4"),
    "policy_preprocessor.json": ("1acDGAjqzeLZHV_16aGXQ6mmb055Js0ao", 1396, "979cebebac7c57012806f54464e58822db381391b765a1d91656b94eee0f9691"),
    "policy_preprocessor_step_3_normalizer_processor.safetensors": ("1Bzgo4vH6HsohzQP8M6VpjA19DIGWo-fK", 7404, "376294edbb1b9ff15a1a18002fb9bdf40f672e3819abec6d75e0408fb709f6e4"),
    "model.safetensors": ("1TJqhJVPWms8GjAh91vujDKKu2DfauspF", 206335152, "3a8218ade8800edaf03f92be53caaaa8d7e653ef202f7acaf6a89a1323d9ab3d"),
    "config.json": ("1ueMoOvJ5wt4gx9YT9CzPp4Z4S52S5eGn", 1740, "09249c4ddd1eb7fb8dc82dae588be7fffa449dfae4dbc0bb810a3a8870147a29"),
}


def _access_token(token_path):
    tok = json.load(open(token_path))
    d = urllib.parse.urlencode({
        "client_id": tok["client_id"], "client_secret": tok["client_secret"],
        "refresh_token": tok["refresh_token"], "grant_type": "refresh_token",
    }).encode()
    return json.load(urllib.request.urlopen("https://oauth2.googleapis.com/token", d))["access_token"]


def fetch(token_path, final_dir):
    socket.setdefaulttimeout(60)
    out = pathlib.Path(final_dir)
    out.mkdir(parents=True, exist_ok=True)
    tok = _access_token(token_path)
    for name, (fid, size, sha) in FILES.items():
        dst, tmp = out / name, out / (name + ".part")
        have = tmp.stat().st_size if tmp.exists() else 0
        done = have >= size  # fully downloaded .part awaiting rename needs no request
        for tries in range(12):
            if done:
                break
            try:
                req = urllib.request.Request(
                    f"https://www.googleapis.com/drive/v3/files/{fid}?alt=media",
                    headers={"Authorization": "Bearer " + tok})
                if have:
                    req.add_header("Range", f"bytes={have}-")
                with urllib.request.urlopen(req) as r, open(tmp, "ab") as f:
                    while True:
                        b = r.read(1 << 24)
                        if not b:
                            break
                        f.write(b)
                        have += len(b)
                if have >= size:
                    done = True
                    break
                print(f"[dl_model] {name} truncated at {have}/{size}, retrying", flush=True)
            except Exception as exc:
                print(f"[dl_model] {name} retry {tries} {type(exc).__name__} have={have}", flush=True)
                time.sleep(3)
        if not done:
            raise SystemExit(f"final_model {name}: download truncated at {have}/{size} bytes")
        tmp.rename(dst)
        got = hashlib.sha256(dst.read_bytes()).hexdigest()
        if dst.stat().st_size != size or got != sha:
            raise SystemExit(f"final_model {name}: size {dst.stat().st_size} sha {got[:12]} != registered")
        print(f"[dl_model] {name} ok {size}", flush=True)
