"""Read only a bounded safetensors header from the immutable public base.

Never downloads tensor data; every response must be HTTP206 with exact range.
This establishes header/key metadata only, not full weight SHA/value coverage.
"""
import json
from pathlib import Path
import struct
import urllib.request
from .core import write


def part(url, first, last):
    request = urllib.request.Request(url, headers={"Range": f"bytes={first}-{last}"})
    with urllib.request.urlopen(request, timeout=40) as response:
        if response.status != 206 or response.headers.get("Content-Range") != f"bytes {first}-{last}/14005618584":
            raise ValueError("Server did not provide exactly the bounded immutable byte range")
        data = response.read(last-first+2)
    if len(data) != last-first+1:
        raise ValueError("Bounded safetensors header response length differs")
    return data


def main():
    root = Path(__file__).resolve().parents[2]
    url = "https://huggingface.co/lerobot/pi0_base/resolve/6e245399ad403ccf02b8112b73cfdc2633068f38/model.safetensors"
    count = struct.unpack("<Q", part(url,0,7))[0]
    if not 0 < count < 2*1024**2: raise ValueError("Unexpected safetensors header size")
    header = json.loads(part(url,8,count+7))
    write(root/"reports/pi0_min_train_20261021/BASE_SAFETENSORS_HEADER.json",
        dict(repo="lerobot/pi0_base", revision="6e245399ad403ccf02b8112b73cfdc2633068f38",
             fetched_bytes=count+8, weights_fetched_bytes=0, full_file_SHA256_verified=False, header=header))
    keys = [k for k in header if k != "__metadata__"]
    print(json.dumps(dict(header_bytes=count, tensor_keys=len(keys),
        embedding_keys=[k for k in keys if "embed_tokens" in k or "lm_head" in k],
        projection_keys=[k for k in keys if "proj" in k and "paligemma_with" not in k])))


if __name__ == "__main__": main()
