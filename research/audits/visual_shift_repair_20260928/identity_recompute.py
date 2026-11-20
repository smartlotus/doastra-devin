"""PushT executor — prove the source archive can regenerate the V3 identity from its own bytes.

`SOURCE_SNAPSHOT_VERIFICATION.json` shows every archived file still hashes to what was recorded. That
is necessary but weaker than the real question: **can a future reader reproduce which run the bytes
belong to?** This recomputes `protocol_digest` from the extracted archive alone — config and bound
source hashes taken out of the zip, not from the working tree — and compares it to the live digest.

It also checks that git will not line-ending-normalise the archive on a later checkout, which is the
failure mode this whole exercise exists to avoid.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(sys.argv[1]).resolve()
sys.path[:0] = [str(ROOT / 'src'), str(ROOT)]

from research.generalization import visual_shift_v3 as v3  # noqa: E402
from spatial.core import digest as canonical_digest  # noqa: E402

manifest = json.loads((OUT / 'SOURCE_SNAPSHOT_MANIFEST.json').read_text(encoding='utf-8-sig'))
archive = ROOT / manifest['archive']['path']
if not archive.is_file():
    raise SystemExit(f'recorded archive is missing: {archive}')
if hashlib.sha256(archive.read_bytes()).hexdigest() != manifest['archive']['sha256']:
    raise SystemExit('the archive bytes no longer match the recorded archive sha256')

live_cfg = v3.load_config(ROOT / 'configs/generalization/l1_visual_shift_v3.json')
live_digest = v3.protocol_digest(live_cfg)

bound_names = sorted(v3.source_hashes())
CONFIG_ARC = 'configs/generalization/l1_visual_shift_v3.json'
with tempfile.TemporaryDirectory(prefix='l1v3_recompute_') as work:
    extract_root = Path(work) / 'tree'
    extract_root.mkdir()
    with zipfile.ZipFile(archive) as handle:
        handle.extractall(extract_root)

    entries = {}
    for info in zipfile.ZipFile(archive).namelist():
        entries[info] = extract_root / info

    extracted_cfg_file = entries[Path(CONFIG_ARC).as_posix()]
    extracted_cfg = json.loads(extracted_cfg_file.read_text(encoding='utf-8-sig'))

    recovered_sources = {}
    missing = []
    for name in bound_names:
        key = Path(name).as_posix()
        if key not in entries:
            missing.append(name)
            continue
        recovered_sources[name] = hashlib.sha256(entries[key].read_bytes()).hexdigest()

    recomputed = canonical_digest({'salt': v3.PROTOCOL, 'config': extracted_cfg,
                                   'sources': recovered_sources})

identical_sources = all(recovered_sources.get(name) == live_hash
                        for name, live_hash in v3.source_hashes().items())
check = {
    'schema': 'l1-v3-source-snapshot-identity-recompute-v1',
    'computed_utc': dt.datetime.now(dt.timezone.utc).isoformat(),
    'archive': str(archive.relative_to(ROOT)),
    'archive_sha256_confirmed_before_use': True,
    'digest_from_working_tree': live_digest,
    'digest_recomputed_from_archive_only': recomputed,
    'identical': live_digest == recomputed,
    'config_equal_after_round_trip': extracted_cfg == live_cfg,
    'bound_sources_recovered': len(recovered_sources),
    'bound_sources_expected': len(bound_names),
    'missing_from_archive': missing,
    'every_recovered_source_hash_equals_live': identical_sources,
    'verdict': 'IDENTITY IS REPRODUCIBLE FROM THE ARCHIVE ALONE'
    if (live_digest == recomputed and not missing and identical_sources
        and extracted_cfg == live_cfg) else 'FAIL',
    'git_will_not_renormalise_the_archive': None,
    'what_this_proves': 'a reviewer who never has this working tree can still establish which frozen '
                        'run these bytes define; the archive is a provenance anchor, not merely a '
                        'collection of copies',
    'what_this_does_not_prove': 'that the corrected algorithm is scientifically right, or that the '
                                'prefix/full run has been executed',
}

probe = subprocess.run(['git', 'check-attr', 'text', 'binary', '--',
                        str(archive.relative_to(ROOT))], cwd=str(ROOT), capture_output=True,
                       text=True).stdout.strip()


def git_object_hash(path, no_filters=False):
    args = ['git', 'hash-object'] + (['--no-filters'] if no_filters else []) + [str(path)]
    return subprocess.run(args, cwd=str(ROOT), capture_output=True, text=True).stdout.strip()


# Decisive test for checkout mangling: `hash-object` applies the clean filter, so if git were going to
# convert line endings the two hashes would differ. A CRLF source is used as the control.
control = ROOT / 'src/spatial/student_train.py'
archive_plain, archive_raw = git_object_hash(archive), git_object_hash(archive, no_filters=True)
control_plain, control_raw = git_object_hash(control), git_object_hash(control, no_filters=True)
check['git_filter_probe'] = {
    'check_attr': probe or '(no attributes set)',
    'archive_hash_object_with_filters': archive_plain,
    'archive_hash_object_no_filters': archive_raw,
    'archive_passes_through_the_clean_filter_unmodified': archive_plain == archive_raw,
    'control_crlf_source_with_filters': control_plain,
    'control_crlf_source_no_filters': control_raw,
    'control_shows_conversion_is_happening': control_plain != control_raw,
    'basis': 'with autocrlf=true and no .gitattributes, git converts files it considers text; the two '
             'hash-object values differ exactly when it does. The archive must match, the CRLF control '
             'must not, so this also proves the probe is not vacuously passing',
}
check['git_will_not_renormalise_the_archive'] = (archive_plain == archive_raw
                                                 and control_plain != control_raw)
check['basis'] = ('the snapshot is stored as a STORED zip precisely so git treats it as binary; the '
                  'loose .py files of this working tree are not safe to rely on across a checkout')
(OUT / 'SOURCE_SNAPSHOT_IDENTITY_RECOMPUTE.json').write_text(json.dumps(check, indent=2) + '\n',
                                                             encoding='utf-8')
print(json.dumps({k: check[k] for k in ('verdict', 'identical', 'config_equal_after_round_trip',
                                        'bound_sources_recovered', 'bound_sources_expected',
                                        'missing_from_archive',
                                        'every_recovered_source_hash_equals_live',
                                        'digest_recomputed_from_archive_only')}, indent=2))
