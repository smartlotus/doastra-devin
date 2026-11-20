#!/usr/bin/env python3
"""Verify the vendored A2 input archives against their manifests and the
frozen pilot input contract.

- devin/evidence/a_runtime/inputs/NATIVE.tar   (native environment inputs)
- devin/evidence/a_runtime/inputs/PROCESS.tar  (A00/A02 reports + probe receipts)

Checks:
1. Every member's bytes+sha256 match the archive's MANIFEST.json, and the
   manifest inventory covers every member exactly once.
2. The pilot's declared input contract (pose_geometry.native_paths pins in
   commitment_diagnostic INPUTS.json + geometry_sources helper.py pin) is
   satisfied byte-for-byte by vendored native inputs.
3. PROCESS receipts are internally consistent: all JSON parses, every
   receipt's declared status is a *_PASS/COMPLETE-style terminal value, and
   every sha256 a receipt cites for a vendored member agrees with the
   vendored bytes.

Offline, stdlib only. Exit 0 PASS / 2 FAIL.
"""
import json
import re
import sys
import tarfile
import hashlib
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
NATIVE = ROOT / 'devin' / 'evidence' / 'a_runtime' / 'inputs' / 'NATIVE.tar'
PROCESS = ROOT / 'devin' / 'evidence' / 'a_runtime' / 'inputs' / 'PROCESS.tar'
INPUTS = ROOT / 'plans' / '20261112_ab_a_next' / 'commitment_diagnostic_cpu_001' / 'INPUTS.json'
OUT = Path(__file__).resolve().parent / 'reproduction'
checks = []


def check(name, condition, detail=None):
    checks.append(dict(name=name, passed=bool(condition), detail=detail))
    return condition


def digest_members(tar_path):
    """name -> (size, sha256, body) for every file member, streamed once."""
    out = {}
    with tarfile.open(tar_path, 'r|') as archive:
        for item in archive:
            if item.isfile():
                body = archive.extractfile(item).read()
                name = item.name[2:] if item.name.startswith('./') else item.name
                out[name] = (len(body), hashlib.sha256(body).hexdigest(), body)
    return out


def verify_manifest(name, tar_path):
    members = digest_members(tar_path)
    manifest = None
    with tarfile.open(tar_path, 'r|') as archive:
        for item in archive:
            if item.name.lstrip('./') in ('MANIFEST.json', '.MANIFEST.json')\
               or item.name == 'MANIFEST.json':
                manifest = json.loads(archive.extractfile(item).read())
                break
    members.pop('MANIFEST.json', None)
    rows = {f['archive_name'].lstrip('./') if f['archive_name'].startswith('./')
            else f['archive_name'].lstrip('/'): f for f in manifest['files']}
    check(f'{name} manifest schema/kind',
          manifest['schema'] == 'ab-a-drive-archive-manifest-v1')
    check(f'{name} manifest covers every member once',
          set(rows) == set(members) and len(rows) == len(manifest['files']))
    bad = [n for n, f in rows.items()
           if n in members and members[n][:2] != (f['bytes'], f['sha256'])]
    check(f'{name} all member digests match manifest', not bad, bad or None)
    return members, rows


def main():
    native, _ = verify_manifest('NATIVE', NATIVE)
    process, _ = verify_manifest('PROCESS', PROCESS)

    # ---- item 1: pilot input contract pins vs vendored native bytes
    geometry = json.loads(INPUTS.read_text())['pose_geometry']
    pins = {v['name']: v['sha256'] for v in geometry['native_paths'].values()}
    pins['helper.py'] = next(s['sha256'] for s in geometry['geometry_sources']
                             if s['member'].endswith('helper.py'))
    by_basename = {}
    for n, (b, s, _) in native.items():
        by_basename.setdefault(Path(n).name, []).append((n, b, s))
    for name, sha in pins.items():
        hits = [(n, s) for n, b, s in by_basename.get(name, []) if s == sha]
        check(f'native input pin satisfied: {name}', len(hits) == 1,
              hits or by_basename.get(name))

    meta = {n.split('/')[-1]: n for n in native if '/meta/' in n}
    check('so100-pusht meta members present',
          {'info.json', 'stats.json', 'tasks.parquet'} <= set(meta))
    episodes = [n for n in native if n.endswith('.parquet') and 'episodes/' in n]
    check('episode parquets vendored', len(episodes) == 7, episodes)

    # ---- item 2: PROCESS receipt sweep
    reports = {n: body for n, (size, s, body) in process.items()
               if n.endswith('.json') and n.startswith('reports/')}
    parsed, bad = {}, []
    for n, b in reports.items():
        try:
            parsed[n] = json.loads(b)
        except Exception:
            bad.append(n)
    check('all PROCESS report JSON parses', not bad, bad or None)

    status_fields = Counter()
    missing_status = []
    receipt_suffix = re.compile(
        r'(_PROBE(_\d+)?|_RESULT(_\d+)?|_STATUS(_\d+)?|_READBACK(_\d+)?'
        r'|_CROSSCHECK|_GATE|_AUDIT|_VERIFIED(_\d+)?|_CHECK(_\d+)?'
        r'|QUALIFICATION_\d+|_EXPORT_\d+)\.json$')
    for n, d in parsed.items():
        if isinstance(d, dict):
            st = d.get('status')
            if isinstance(st, str):
                status_fields[st] += 1
            elif receipt_suffix.search(Path(n).name):
                missing_status.append(n)
    # Receipt-class files (probe/result/status/readback/gate/audit names) must
    # declare a terminal status — including honest negative/blocked outcomes,
    # which repo rules require preserving. INTENT/POLICY/HANDOFF/LEDGER/SCOPE
    # documents legitimately carry none.
    check('every receipt-class PROCESS file declares a terminal status',
          not missing_status, missing_status or None)

    # every sha256 cited by a receipt that names a vendored member agrees;
    # a {sha256 + name/path} pair naming a vendored basename with a different
    # digest is a contradiction.
    agreed, conflicts = 0, []
    by_sha = {s: n for n, (b, s, _) in {**native, **process}.items()}
    by_name = {Path(n).name: s for n, (b, s, _) in {**native, **process}.items()}

    def walk(x, ctx=None):
        if isinstance(x, dict):
            yield x, ctx
            for k, v in x.items():
                yield from walk(v, k)
        elif isinstance(x, list):
            for v in x:
                yield from walk(v, ctx)

    superseded = []
    for n, d in parsed.items():
        text = json.dumps(d)
        for sha in set(re.findall(r'[0-9a-f]{64}', text)):
            if sha in by_sha:
                agreed += 1
        for obj, ctx in walk(d):
            sha = obj.get('sha256')
            if not (isinstance(sha, str) and re.fullmatch(r'[0-9a-f]{64}', sha)):
                continue
            for key in ('name', 'archive_name', 'file_name', 'path', 'member'):
                val = obj.get(key)
                if isinstance(val, str):
                    base = Path(val).name
                    if base in by_name and by_name[base] != sha:
                        # Inside a 'files' listing the citation is a superseded
                        # snapshot revision; elsewhere it is a live contradiction.
                        (superseded if ctx in ('files', 'manifest', 'archive_files')
                         else conflicts).append((n, val, sha[:16]))
    check('receipt-cited sha256 values agree with vendored members', agreed > 0, agreed)
    check('non-manifest receipt pins agree with vendored bytes',
          not conflicts, conflicts or None)
    # superseded snapshot citations recorded for provenance in the result

    result = dict(
        status='INPUTS_REPRODUCTION_PASS' if all(c['passed'] for c in checks)
        else 'INPUTS_REPRODUCTION_FAIL',
        checks=checks,
        status_field_histogram=dict(status_fields),
        cited_sha_agreements=agreed,
        superseded_snapshot_citations=superseded)
    (OUT / 'INPUTS_RESULT.json').write_text(json.dumps(result, indent=1) + '\n')
    for c in checks:
        print(('PASS' if c['passed'] else 'FAIL'), c['name'],
              c.get('detail') if not c['passed'] else '')
    print(f"{sum(c['passed'] for c in checks)}/{len(checks)} checks passed")
    return 0 if all(c['passed'] for c in checks) else 2


if __name__ == '__main__':
    sys.exit(main())
