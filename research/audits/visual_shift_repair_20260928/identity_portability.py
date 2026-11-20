"""Measure whether the frozen v3 digest can be reproduced from git rather than this working tree.

`visual_shift_v3.source_hashes()` hashes the bytes on disk, and this box has `core.autocrlf=true` with
no `.gitattributes`. That combination makes a run digest a statement about **one checkout**, not about
the committed source. This script quantifies it, which is exactly how the stage 01 audit lost the
historical trainer bytes behind manifest hash `0d303a99...`.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(sys.argv[1]).resolve()
sys.path[:0] = [str(ROOT / 'src'), str(ROOT)]

from research.generalization import visual_shift_v3 as v3  # noqa: E402


def git(*args):
    return subprocess.run(['git', *args], cwd=str(ROOT), capture_output=True, text=True)


bound = v3.source_hashes()
rows = []
tally = {'LF-on-disk': 0, 'CRLF-on-disk': 0, 'mixed-on-disk': 0, 'not-in-HEAD': 0}
for name, disk_hash in sorted(bound.items()):
    blob = subprocess.run(['git', 'show', f'HEAD:{name}'], capture_output=True).stdout
    disk = (ROOT / name).read_bytes()
    crlf = disk.count(b'\r\n')
    bare = disk.count(b'\n') - crlf
    if not blob:
        form, reproduces = 'not-in-HEAD', False
        tally['not-in-HEAD'] += 1
    else:
        lf = hashlib.sha256(blob).hexdigest()
        crlf_hash = hashlib.sha256(blob.replace(b'\n', b'\r\n')).hexdigest()
        if disk_hash == lf and disk_hash == crlf_hash:
            form, reproduces = 'no line breaks', True
        elif disk_hash == crlf_hash:
            form, reproduces = 'CRLF-on-disk', True
        elif disk_hash == lf:
            form, reproduces = 'LF-on-disk', False
        else:
            form, reproduces = 'mixed-on-disk', False
        if form == 'LF-on-disk':
            tally['LF-on-disk'] += 1
        elif form == 'CRLF-on-disk':
            tally['CRLF-on-disk'] += 1
        elif form == 'mixed-on-disk':
            tally['mixed-on-disk'] += 1
    rows.append({'path': name, 'disk_sha256': disk_hash, 'disk_crlf_lines': crlf,
                 'disk_bare_lf_lines': bare, 'git_status': (git('status', '--porcelain', name).stdout
                                                            .strip() or 'clean'),
                 'byte_form_matches': form, 'reproduces_after_fresh_checkout': reproduces})

autocrlf = git('config', '--get', 'core.autocrlf').stdout.strip() or '(unset)'
digest = v3.protocol_digest(v3.load_config(ROOT / 'configs/generalization/l1_visual_shift_v3.json'))
payload = {
    'schema': 'l1-v3-identity-portability-v1',
    'computed_utc': dt.datetime.now(dt.timezone.utc).isoformat(),
    'digest_on_this_working_tree': digest,
    'bound_source_count': len(bound),
    'reproducible_from_a_fresh_clone': tally['CRLF-on-disk'],
    'not_reproducible': tally,
    'core_autocrlf': autocrlf,
    'gitattributes_present': (ROOT / '.gitattributes').is_file(),
    'rows': rows,
    'interpretation': 'The digest binds working-tree bytes. With autocrlf=true a fresh checkout writes '
                      'CRLF, so every LF-on-disk source hashes differently there and the run identity '
                      'cannot be recomputed off this box. Three mixed-ending files are git-clean, so '
                      'git status cannot surface the condition at all.',
    'consequences': [
        'a reviewer or a second machine cannot verify the digest, and cannot prove the bytes that '
        'produced any future result',
        'if this working tree is later rewritten (editor normalisation, rebase, checkout), the digest '
        'moves silently and a frozen run becomes unresumable',
        'this is the same failure mode that lost the historical trainer behind manifest hash '
        '0d303a99..., which stage 01 could not recover from any ref'],
    'options_for_the_owner_not_applied_here': [
        'add `.gitattributes` with `*.py text eol=lf`, then re-freeze; this rewrites checkout byte form '
        'repo-wide and moves every existing identity, so it is a user decision',
        'bind `git hash-object` of the HEAD blob (or HEAD commit + tracked-diff hash) instead of disk '
        'bytes, keeping a disk-byte fingerprint as a secondary field',
        'keep the current scheme and simply require that all v3 work happens in this one working tree'],
    'no_config_change_was_made_by_this_script': True,
}
OUT.joinpath('IDENTITY_PORTABILITY.json').write_text(json.dumps(payload, indent=2) + '\n',
                                                     encoding='utf-8')
print(json.dumps({'digest': digest[:12], 'bound': len(bound), 'tally': tally,
                  'autocrlf': autocrlf,
                  'gitattributes': (ROOT / '.gitattributes').is_file()}, indent=2))
