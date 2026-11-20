"""PushT executor — write-once byte-preserving source archive for the frozen V3 identity.

Directed by `plans/20260928_v02_staged/NEXT_AFTER_03_05.md` §2. It preserves the **exact working-tree
bytes** of every source the V3 digest binds, plus the config and bundle identity and a dependency
inventory, then proves that an isolated byte-preserving extraction reproduces every recorded raw hash.

Deliberate choices the instruction required:

* identity stays the working-tree raw hash. A HEAD blob hash is recorded as **secondary metadata only**,
  because HEAD can omit working-tree changes and need not contain the bytes that were executed;
* nothing is line-ending normalised, and no existing freeze is rewritten;
* the archive is a STORED (uncompressed) zip so git treats it as binary and cannot renormalise the
  members on a later checkout — the exact problem this archive exists to survive;
* if any bound runtime source had to change, the digest would have to move. It did not, so
  `554a84961a4d` is retained and that retention is verified rather than assumed.

Read-only over every run, cache and designated dependency. Writes only into the new supplement
directory, and refuses to overwrite a populated one.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(sys.argv[1]).resolve()
if OUT.exists() and any(OUT.iterdir()):
    raise SystemExit(f'refusing to write into a non-empty supplement directory: {OUT}')
OUT.mkdir(parents=True, exist_ok=True)
sys.path[:0] = [str(ROOT / 'src'), str(ROOT), str(ROOT / 'scripts')]

from research.generalization import visual_shift_v3 as v3  # noqa: E402

RETAINED_DIGEST12 = '554a84961a4d'
CONFIG_V3 = 'configs/generalization/l1_visual_shift_v3.json'
RUN_DIR_NAME = f'l1_visual_shift_{RETAINED_DIGEST12}'
SITE = Path('C:/Users/28389/Desktop/lerobot/so101-workspace/envs/so101/lib/site-packages/lerobot')
ARCHIVE = OUT / f'l1_visual_shift_v3_{RETAINED_DIGEST12}_source_snapshot.zip'


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def sha256_file(path):
    with Path(path).open('rb') as handle:
        return sha256_bytes(handle.read())


def git_text(*args, required=True):
    """Run git and return stdout.

    `required` exists because the first version of this helper took the subcommand as a disposable
    first argument, silently produced empty strings for git_head, git_branch and core.autocrlf, and
    reported every tracked file as untracked. A metadata field that defaults to '' is a lie that
    looks like data, so failures now raise unless the caller genuinely wants an optional answer.
    """
    result = subprocess.run(['git', *args], cwd=str(ROOT), capture_output=True, text=True)
    if result.returncode != 0:
        if required:
            raise SystemExit(f'git {" ".join(args)} exited {result.returncode}: '
                             f'{result.stderr.strip()[:160]}')
        return ''
    return result.stdout.strip()


def git_blob(path):
    """`hash-object` of the HEAD blob — secondary metadata, never the primary identity."""
    blob = subprocess.run(['git', 'show', f'HEAD:{path.as_posix()}'], capture_output=True).stdout
    if not blob:
        return None
    return {'git_hash_object_head_blob': hashlib.sha256(
        b'blob %d\0' % len(blob) + blob).hexdigest(),
        'head_blob_lf_text_sha256': sha256_bytes(blob),
        'head_blob_as_crlf_sha256': sha256_bytes(blob.replace(b'\n', b'\r\n'))}


EXTERNAL_PREFIXES = (('external_readonly/lerobot/', SITE),
                     ('external_readonly/source_workspace/',
                      Path('C:/Users/28389/Desktop/lerobot/so101-workspace')))


def archive_name(path):
    """Project-relative inside the repo; a labelled read-only prefix outside it.

    Always forward slashes: zip entry names are POSIX, and a backslash key here would not survive a
    round trip through the archive's own namelist.
    """
    resolved = path.resolve()
    try:
        return resolved.relative_to(ROOT).as_posix()
    except ValueError:
        pass
    for prefix, base in EXTERNAL_PREFIXES:
        try:
            return prefix + resolved.relative_to(base).as_posix()
        except ValueError:
            continue
    raise SystemExit(f'cannot place {resolved} in the archive: it is under no known root')


def resolve_archive_name(arc):
    """Inverse of archive_name, so verification can find the original bytes."""
    for prefix, base in EXTERNAL_PREFIXES:
        if arc.startswith(prefix):
            return base / arc[len(prefix):]
    return ROOT / arc


def line_form(path):
    data = Path(path).read_bytes()
    crlf = data.count(b'\r\n')
    bare = data.count(b'\n') - crlf
    if not data:
        return 'empty'
    if crlf and bare:
        return 'mixed'
    return 'crlf' if crlf else 'lf' if bare else 'no-line-breaks'


# --- membership: what must be preserved -----------------------------------------------------------
cfg = v3.load_config(ROOT / CONFIG_V3)
digest = v3.protocol_digest(cfg)
if digest[:12] != RETAINED_DIGEST12:
    raise SystemExit(f'V3 digest is {digest[:12]}, not the retained {RETAINED_DIGEST12}; '
                     'a bound source moved. Do not patch this freeze — mint a new identity.')

members = []          # (project-relative Path, category)
for name in sorted(v3.source_hashes()):
    members.append((ROOT / name, 'digest-bound source'))
members.append((ROOT / CONFIG_V3, 'v3 executable config'))
members.append((ROOT / v3.SCOPED_BUNDLE, '24-ID scoped statistics bundle'))
members.append((ROOT / v3.V1_CONFIG, 'parent v1 config (derivation base)'))
v1_bundle = ROOT / json.loads((ROOT / v3.V1_CONFIG).read_text(encoding='utf-8-sig'))['data']['bundle']
members.append((v1_bundle, 'source data bundle (40-ID, referenced by the scoped bundle)'))
for extra in (ROOT / 'runs' / RUN_DIR_NAME / 'FREEZE.json',):
    members.append((extra, 'v3 freeze summary'))
for manifest in sorted((ROOT / 'runs' / RUN_DIR_NAME / 'manifests').glob('*.json')):
    members.append((manifest, 'v3 manifest'))
for name in ('policies/factory.py', 'policies/act/modeling_act.py', 'policies/act/processor_act.py',
             'policies/act/configuration_act.py', 'policies/pretrained.py',
             'processor/normalize_processor.py', 'processor/pipeline.py',
             'processor/converters.py', 'processor/batch_processor.py'):
    members.append((SITE / name, 'external read-only execution dependency (lerobot 0.4.4)'))
from spatial.core import source_files as spatial_source_files
template_config = spatial_source_files()['act'] / 'config.json'
members.append((template_config, 'ACT template config (bound into every training identity)'))

seen, unique = set(), []
for path, category in members:
    resolved = path.resolve()
    if resolved in seen:
        continue
    seen.add(resolved)
    unique.append((path, category))

records = []
with zipfile.ZipFile(ARCHIVE, 'w', compression=zipfile.ZIP_STORED, allowZip64=True) as archive:
    for path, category in unique:
        if not path.is_file():
            raise SystemExit(f'membership is incomplete: {path} is not a file')
        data = path.read_bytes()
        raw = sha256_bytes(data)
        arc = archive_name(path)
        info = zipfile.ZipInfo(arc, date_time=dt.datetime.fromtimestamp(
            path.stat().st_mtime).timetuple()[:6])
        info.compress_type = zipfile.ZIP_STORED
        info.external_attr = 0o600 << 16
        archive.writestr(info, data)
        records.append({'archive_path': arc, 'origin_path': str(path), 'category': category,
                        'bytes': len(data), 'raw_sha256': raw, 'working_tree_line_form': line_form(path),
                        'git_tracked': bool(git_text('ls-files', '--', arc)),
                        'secondary_git_blob_identity': git_blob(Path(arc)) if git_text(
                            'ls-files', '--', arc) else None})

archive_sha = sha256_file(ARCHIVE)

# --- verification: extract into an isolated directory and re-hash everything -----------------------
mismatches, verified = [], 0
with tempfile.TemporaryDirectory(prefix='l1v3_verify_') as work:
    extract_root = Path(work) / 'extracted'
    extract_root.mkdir()
    with zipfile.ZipFile(ARCHIVE) as archive:
        names = archive.namelist()
        if archive.testzip() is not None:
            raise SystemExit('the archive is corrupt')
        archive.extractall(extract_root)
    by_name = {record['archive_path']: record for record in records}
    for name in names:
        target = extract_root / name
        extracted = sha256_file(target)
        record = by_name[name]
        if extracted != record['raw_sha256']:
            mismatches.append({'path': name, 'recorded': record['raw_sha256'],
                               'extracted': extracted})
        else:
            verified += 1
        # the original working-tree bytes must still equal the archive too
        original = resolve_archive_name(name)
        if original.is_file() and sha256_file(original) != record['raw_sha256']:
            mismatches.append({'path': name, 'stage': 'working tree moved after archiving',
                               'recorded': record['raw_sha256']})
    extraction_member_count = len(names)

post_digest = v3.protocol_digest(v3.load_config(ROOT / CONFIG_V3))
verification = {
    'schema': 'l1-v3-source-snapshot-verification-v1',
    'computed_utc': dt.datetime.now(dt.timezone.utc).isoformat(),
    'archive': str(ARCHIVE.relative_to(ROOT)), 'archive_sha256': archive_sha,
    'archive_compression': 'ZIP_STORED (uncompressed; git treats .zip as binary so a later checkout '
                           'cannot renormalise the members)',
    'members_recorded': len(records), 'extraction_member_count': extraction_member_count,
    'raw_hashes_reproduced_from_isolated_extraction': verified,
    'hash_mismatches': mismatches,
    'verdict': 'PASS' if verified == len(records) and not mismatches and extraction_member_count
    == len(records) else 'FAIL',
    'identity_still_retained': {
        'digest_before_archiving': digest,
        'digest_after_archiving': post_digest,
        'unchanged': digest == post_digest,
        'expected12': RETAINED_DIGEST12,
        'retained': post_digest[:12] == RETAINED_DIGEST12,
        'statement': 'no bound runtime source was modified, so the frozen identity is kept and no '
                     'stale authorization is created',
    },
    'line_form_distribution': {
        form: sum(1 for record in records if record['category'] == 'digest-bound source'
                  and record['working_tree_line_form'] == form)
        for form in ('lf', 'crlf', 'mixed', 'no-line-breaks')},
    'digest_bound_reproducible_from_fresh_clone': sum(
        1 for record in records if record['category'] == 'digest-bound source'
        and record['working_tree_line_form'] == 'crlf'),
    'digest_bound_total': sum(1 for record in records if record['category'] == 'digest-bound source'),
    'secondary_only': 'git blob and canonical-text hashes are recorded as metadata and were NOT used '
                      'as the run identity, per the instruction',
}
(OUT / 'SOURCE_SNAPSHOT_VERIFICATION.json').write_text(json.dumps(verification, indent=2) + '\n',
                                                        encoding='utf-8')

# --- inventory and manifest ------------------------------------------------------------------------
import numpy
import torch
import lerobot

inventory = {
    'interpreter': sys.version.split()[0], 'executable': sys.executable,
    'numpy': numpy.__version__, 'torch': torch.__version__, 'lerobot': lerobot.__version__,
    'lerobot_prefix': str(SITE),
    'cuda_available_at_inventory_time': torch.cuda.is_available(),
    'core_autocrlf': git_text('config', '--get', 'core.autocrlf', required=False) or '(unset)',
    'gitattributes_present': (ROOT / '.gitattributes').is_file(),
    'git_head': git_text('rev-parse', 'HEAD'),
    'git_branch': git_text('rev-parse', '--abbrev-ref', 'HEAD'),
    'act_template_config_sha256': sha256_file(template_config),
    'backbone_sha256': (lambda p: sha256_file(p) if p.is_file() else None)(
        ROOT / '.runtime/cache/torch/hub/checkpoints/resnet18-f37072fd.pth'),
    'platform': sys.platform,
}
manifest = {
    'schema': 'l1-v3-source-snapshot-manifest-v1',
    'task_id': 'L1-P01-source-preservation',
    'directed_by': 'plans/20260928_v02_staged/NEXT_AFTER_03_05.md section 2',
    'computed_utc': dt.datetime.now(dt.timezone.utc).isoformat(),
    'protocol': v3.PROTOCOL, 'protocol_digest': digest, 'digest12': digest[:12],
    'identity_basis': 'raw sha256 of exact working-tree bytes (primary). Git blob hashes are secondary '
                      'metadata only.',
    'write_once': 'this directory and archive are created once; a second run into a populated '
                  'directory refuses rather than rewriting provenance',
    'archive': {'path': str(ARCHIVE.relative_to(ROOT)), 'sha256': archive_sha,
                'compression': 'stored', 'members': len(records)},
    'categories': {category: sum(1 for r in records if r['category'] == category)
                   for category in sorted({r['category'] for r in records})},
    'files': records,
    'dependency_inventory': inventory,
    'not_included_and_why': [
        'resnet18-f37072fd.pth (45 MB): hash recorded in dependency_inventory; it is a verified '
        'external asset, not source we author',
        'the 51 GB LeRobot read-only dataset copy and per-episode trajectories: out of scope for a '
        'source archive and excluded from git by the recorded project backup policy',
        'src/spatial/*.py beyond the four the digest binds: the digest binds what the audit named; the '
        'full code_fingerprint of src/ is reproduced by SOURCE_ALIGNMENT.json in the prior readiness '
        'report'],
    'limitations_still_open': [
        'an archive preserves provenance; it does not prove the algorithm is scientifically correct',
        'the archive lives inside this repository, so it inherits whatever the owner later decides '
        'about committing it; it must be committed as a binary, which a .zip already is'],
}
(OUT / 'SOURCE_SNAPSHOT_MANIFEST.json').write_text(json.dumps(manifest, indent=2) + '\n',
                                                   encoding='utf-8')

print(json.dumps({'verdict': verification['verdict'], 'members': len(records),
                  'categories': manifest['categories'],
                  'verified_hashes': verified, 'mismatches': len(mismatches),
                  'digest_retained': verification['identity_still_retained']['retained'],
                  'digest_after': post_digest[:12],
                  'line_form_distribution': verification['line_form_distribution'],
                  'clone_reproducible': f"{verification['digest_bound_reproducible_from_fresh_clone']}"
                                        f"/{verification['digest_bound_total']}",
                  'archive_sha256': archive_sha[:16],
                  'lerobot': inventory['lerobot'], 'torch': inventory['torch']}, indent=2))
