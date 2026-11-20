"""Actual Linux filesystem probe; no Colab imports, credentials, or VM calls."""
from pathlib import Path
import hashlib
import json
import sys

root = Path(__file__).resolve().parents[2]
name = 'pusht_pool_a160_20261021_v1'
package = json.loads((root/'reports'/name/'PACKAGE.json').read_text(encoding='utf8'))
raw = package['archive']
normalized = raw.replace('\\', '/')
target = (root/normalized).resolve()
target.relative_to(root.resolve())
if sys.platform != 'linux' or not target.is_file():
    raise RuntimeError('Require an actual Linux/WSL read of the normalized deployment input')
digest = hashlib.sha256(target.read_bytes()).hexdigest()
if digest != package['sha256']:
    raise ValueError('Linux-read package SHA differs')
bootstrap = root/'scripts/colab_cli_20261020/cloud_pool_a_entry.py'
if not bootstrap.is_file():
    raise FileNotFoundError('Actual Linux bootstrap input missing')
result = dict(status='PASS_ACTUAL_WSL_FILESYSTEM_PATH_AND_HASH_NO_CLOUD',
    platform=sys.platform, original_manifest_path_exists=(root/raw).is_file(),
    normalized_path=normalized, normalized_path_exists=True,
    bytes=target.stat().st_size, archive_sha256=digest,
    bootstrap_exists=True, cloud_assignments=0, native_calls=0,
    scope='Actual Linux filesystem read using the exact payload path/hash, not a cloud upload test')
(root/'reports'/name/'WSL_PATH_PREFLIGHT.json').write_text(json.dumps(result, indent=2)+'\n', encoding='utf8')
print(json.dumps(result))
