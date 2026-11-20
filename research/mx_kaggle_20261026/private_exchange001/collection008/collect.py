"""Root-invoked read-only collector using the original ordered archive reader."""
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
import tarfile
from datetime import datetime, timezone
from research.act_time_mix_20261021.formal_v1.output_transport import read_final, validate

ROOT=Path(__file__).resolve().parents[4]
FROZEN=ROOT/'reports/mx_kaggle_20261026/private_exchange001/launch008_prefix_fix/frozen001'
SUBMISSION=dict(kernel_id=140970623,version=1,ref='lotus30/mx-original500-24-launch008')
NONCE='0a3bd903377247abb1376a0ea8309f4e'
BOOT='f2ff6498-0815-4393-923c-439ea1fa5c40'
CONTRACT='f6060a1f5ef8c8e87cf36fa34712eb8b056b46e076af1040ef779dcab1cc17dd'
ENDPOINT=SUBMISSION['ref']+'@'+NONCE

def read(path):return json.loads(Path(path).read_bytes())
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as source:
        for block in iter(lambda:source.read(1024**2),b''):h.update(block)
    return h.hexdigest()

def terminal(path, expected_sha):
    if sha(path)!=expected_sha:raise ValueError('Exact root-collected terminal bytes required')
    if read(FROZEN/'lifecycle/SUBMISSION.json')!=SUBMISSION:raise ValueError('Exact MX008 submission required')
    frozen=read(FROZEN/'FROZEN.json');cfg=read(FROZEN/'CONFIG.json')
    if sha(FROZEN/'CONFIG.json')!=frozen['config_sha256'] or sha(FROZEN/'notebook.ipynb')!=frozen['notebook_sha256']:
        raise ValueError('Original MX008 freeze changed')
    if cfg['nonce']!=NONCE or cfg['kernel_ref']!=SUBMISSION['ref']:raise ValueError('Exact MX008 nonce required')
    value=read(path);child=value['child_exit']
    if (value['endpoint']!=ENDPOINT or value['contract_sha256']!=CONTRACT
        or value['status']!='CLOSED_ARCHIVE_PERSISTED_REQUIRES_ROOT_ACCEPTANCE'
        or value['terminal_provider_commit'] is not True or child['owner']['boot_id']!=BOOT
        or child['live_group_members']!=[] or child['stdout_closed'] is not True
        or child['returncode']!=value['child_returncode']):
        raise ValueError('Exact closed MX008 archive publication required')
    validate(value['provider'])
    artifact=value['provider']['artifact']
    if any(value['archive'][k]!=artifact[k] for k in ('bytes','sha256')):
        raise ValueError('Terminal artifact identity mismatch')
    return value

def collect(terminal_path, terminal_sha, output, api_factory, boundary, *, min_free_bytes):
    """Root supplies its original authorized API/boundary; no auth export or writes.

    Provider effects are original GET-only read_final. Caller independently verifies
    the Kaggle output belongs to exact kernel/version/source before passing its SHA.
    """
    value=terminal(terminal_path,terminal_sha)
    output=Path(output).resolve();output.relative_to(ROOT)
    if type(min_free_bytes) is not int or min_free_bytes<2*1024**3:
        raise ValueError('Root filesystem/B1 reserve of at least 2GiB required')
    existing=output.parent
    while not existing.exists():existing=existing.parent
    if shutil.disk_usage(existing).free<value['archive']['bytes']+min_free_bytes:
        raise ValueError('Insufficient space for archive and root reserve')
    output.mkdir(parents=True,exist_ok=False)
    pending=output/'FINAL.tar.pending'
    with pending.open('xb') as sink:
        proof=read_final(value['provider'],api_factory,boundary,sink)
        sink.flush();__import__('os').fsync(sink.fileno())
    if sha(pending)!=value['archive']['sha256'] or pending.stat().st_size!=value['archive']['bytes']:
        raise ValueError('Whole archive differs from exact terminal')
    rows={}
    with tarfile.open(pending) as archive:
        for member in archive:
            path=PurePosixPath(member.name)
            if (not member.isfile() or path.is_absolute() or '..' in path.parts
                or '\\' in member.name or ':' in member.name or path.parts[0]!='run'
                or 'private' in path.parts or member.name in rows):
                raise ValueError('Unsafe or duplicate scientific archive member')
            rows[member.name]=dict(bytes=member.size)
        identity=archive.extractfile('run/IDENTITY.json')
        if identity is None:raise ValueError('Original run identity missing')
        run=json.load(identity)
        if run['endpoint']!=ENDPOINT or run['contract_sha256']!=CONTRACT:
            raise ValueError('Archive belongs to another run')
    if len(rows)!=value['archive']['members']:raise ValueError('Original archive inventory differs')
    pending.rename(output/'FINAL.tar')
    receipt=dict(observed_utc=datetime.now(timezone.utc).isoformat(),
        status='MX008_ORIGINAL_ARCHIVE_FULL_READBACK_NOT_SCIENTIFIC_ACCEPTANCE',
        submission=SUBMISSION,endpoint=ENDPOINT,terminal_sha256=terminal_sha,
        archive=value['archive'],child_returncode=value['child_returncode'],
        readback=proof,members=rows,scientific_acceptance=False,provider_release_verified=False)
    with (output/'READBACK.json').open('x',encoding='utf-8') as out:json.dump(receipt,out,indent=2);out.write('\n')
    return receipt
