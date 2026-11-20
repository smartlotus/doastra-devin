"""Short, fail-closed network probes for the ModelScope AMD runtime.

This module deliberately performs only bounded Range requests.  It never
downloads weights, datasets, or package indexes in full and never reads
credentials from the environment.
"""
from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request
try:
    from .https_transport import open_direct as urlopen
except ImportError:
    from https_transport import open_direct as urlopen

_MS_REV = '28c2fce214fd3fedbf0691bb1023705578460968'
DEFAULT_SOURCES = (
    {"name": "modelscope_weight_artifact", "kind": "artifact", "expected_size": 14005618584, "required": True,
     "url": f"https://www.modelscope.cn/models/lerobot/pi0_base/resolve/{_MS_REV}/model.safetensors"},
    {"name": "modelscope_config_file", "expected_size": 1895, "required": True,
     "url": f"https://www.modelscope.cn/models/lerobot/pi0_base/resolve/{_MS_REV}/config.json"},
    {"name": "torch_artifact", "kind": "artifact", "expected_size": 5383622616, "required": True,
     "url": "https://download-r2.pytorch.org/whl/rocm7.1/torch-2.10.0%2Brocm7.1-cp312-cp312-manylinux_2_28_x86_64.whl"},
    {"name": "torchvision_artifact", "kind": "artifact", "expected_size": 3520321, "required": True,
     "url": "https://download-r2.pytorch.org/whl/rocm7.1/torchvision-0.25.0%2Brocm7.1-cp312-cp312-manylinux_2_28_x86_64.whl"},
    {"name": "triton_rocm_artifact", "kind": "artifact", "expected_size": 302480643, "required": True,
     "url": "https://download-r2.pytorch.org/whl/triton_rocm-3.6.0-cp312-cp312-linux_x86_64.whl"},
    {"name": "pypi_absl_artifact", "kind": "artifact", "expected_size": 137673, "required": True,
     "url": "https://files.pythonhosted.org/packages/b3/7d/01e62f59e4166af1be6238d9f2b7f3453630c51b8044b412d05b5606532a/absl_py-2.5.1-py3-none-any.whl"},
    {"name": "hf_exact_source_diagnostic", "required": False,
     "url": "https://huggingface.co/lerobot/pi0_base/resolve/6e245399ad403ccf02b8112b73cfdc2633068f38/model.safetensors"},
)
_RANGE_RE = re.compile(r"^bytes\s+(\d+)-(\d+)/(\d+|\*)$")


def _validate_url(url: str) -> None:
    parsed = urlsplit(url)
    if parsed.scheme != "https" or not parsed.hostname or parsed.username or parsed.password:
        raise ValueError("probe URLs must be credential-free HTTPS URLs")


def _content_range(value: str | None) -> dict | None:
    if not value:
        return None
    match = _RANGE_RE.match(value.strip())
    if not match:
        return None
    return {"start": int(match.group(1)), "end": int(match.group(2)),
            "total": None if match.group(3) == "*" else int(match.group(3))}


def probe(source: dict, timeout: float = 8.0, sample_bytes: int = 65536) -> dict:
    """Probe one source and return evidence without raising on network errors."""
    name, url = str(source["name"]), str(source["url"])
    _validate_url(url)
    if not 0 < timeout <= 15 or not 0 < sample_bytes <= 65536:
        raise ValueError('Probe bounds: timeout<=15s, sample<=64KiB')
    started = time.monotonic()
    result = {"name": name, "host": urlsplit(url).hostname, "required": bool(source.get("required", True)),
              "request": {"method": "GET", "range": f"bytes=0-{sample_bytes - 1}"}}
    request = Request(url, headers={"Range": f"bytes=0-{sample_bytes - 1}",
                                    "Accept-Encoding": "identity",
                                    "User-Agent": "pi0-amd-network-probe/1"})
    try:
        with urlopen(request, timeout=timeout) as response:
            _validate_url(response.geturl())
            body = bytearray()
            while len(body) < sample_bytes:
                if time.monotonic()-started >= timeout:
                    raise TimeoutError('Probe read deadline')
                chunk = response.read1(sample_bytes-len(body))
                if not chunk:
                    break
                body.extend(chunk)
            headers = response.headers
            cr = _content_range(headers.get("Content-Range"))
            result.update({"status": "ok", "http_status": int(response.status),
                           "content_type": headers.get("Content-Type"),
                           "content_length": int(headers["Content-Length"]) if headers.get("Content-Length", "").isdigit() else None,
                           "content_range": cr, "etag": headers.get("ETag"),
                           "sample_bytes": len(body)})
            if cr and cr["total"] is not None:
                result["total_bytes"] = cr["total"]
            else:
                result["total_bytes"] = result["content_length"]
            if response.status not in (200, 206) or not body:
                result['status'] = 'invalid_response'
            if source.get('kind') == 'artifact':
                total = cr['total'] if cr and cr['total'] is not None else result.get('content_length')
                result['range_supported'] = response.status == 206
                if response.status == 206:
                    if not cr or cr['start'] != 0 or cr['end'] != len(body)-1:
                        result['status'] = 'invalid_range'
                    elif total != source.get('expected_size'):
                        result['status'] = 'size_mismatch'
                elif response.status == 200:
                    # Some mirrors answer with the whole object; exact length still
                    # proves identity, only resume is unavailable.
                    if total != source.get('expected_size'):
                        result['status'] = 'size_mismatch'
                else:
                    result['status'] = 'unexpected_status'
                if 'text/html' in (headers.get('Content-Type') or '').lower():
                    result['status'] = 'unexpected_html'
    except HTTPError as exc:
        result.update({"status": "http_error", "http_status": int(exc.code),
                       "error": type(exc).__name__, "sample_bytes": 0})
    except (URLError, TimeoutError, OSError, ValueError) as exc:
        result.update({"status": "unreachable", "error": type(exc).__name__,
                       "sample_bytes": 0})
    result["elapsed_seconds"] = max(time.monotonic() - started, 0.000001)
    rate = result["sample_bytes"] / result["elapsed_seconds"] if result["elapsed_seconds"] else 0.0
    result["sample_rate_bytes_per_second"] = round(rate, 2)
    total = result.get("total_bytes")
    result["estimated_full_seconds"] = round(total / rate, 1) if total and rate > 0 else None
    return result


def run(sources=DEFAULT_SOURCES, timeout: float = 8.0, sample_bytes: int = 65536) -> dict:
    if not 1 <= len(sources) <= 8:
        raise ValueError('1 to 8 source probes per bounded attempt')
    for source in sources:
        _validate_url(source['url'])
        if source.get('kind') == 'artifact' and (type(source.get('expected_size')) is not int or source['expected_size'] <= 0):
            raise ValueError('Artifact probe requires exact expected_size')
    rows = [probe(item, timeout=timeout, sample_bytes=sample_bytes) for item in sources]
    critical = [row["name"] for row in rows if row["required"] and row["status"] != "ok"]
    admission = any(s.get('required', True) and s.get('kind') == 'artifact' for s in sources)
    return {"schema": "pi0.amd.network_probe.v1", "status": 'BLOCKED' if critical else ('PASS' if admission else 'DIAGNOSTIC_ONLY'),
            "critical_failures": critical, "sources": rows,
            "created_unix": time.time(), "timeout_seconds": timeout,
            "sample_bytes": sample_bytes}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, help="JSON list of {name,url,required} sources")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--timeout", type=float, default=8.0)
    parser.add_argument("--sample-bytes", type=int, default=65536)
    args = parser.parse_args()
    sources = json.loads(args.config.read_text(encoding="utf-8")) if args.config else list(DEFAULT_SOURCES)
    if not isinstance(sources, list) or not sources:
        raise ValueError("network config must be a non-empty JSON list")
    result = run(sources, timeout=args.timeout, sample_bytes=args.sample_bytes)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x', encoding='utf-8') as stream:
        stream.write(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(result, ensure_ascii=False))
    return 0 if result["status"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
