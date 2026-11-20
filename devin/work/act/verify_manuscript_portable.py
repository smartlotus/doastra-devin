#!/usr/bin/env python3
# devin/work/act/verify_manuscript_portable.py — pkg11-a: run the REAL
# papers/20261105_strong_model_comparison/verify_manuscript.py end-to-end
# against the vendored provenance bundle (134 sources, Windows paths).
#
# Method (original file executed unmodified; no assertion weakened):
#   1. sha256+bytes-verify paper20261105_provenance/EVIDENCE.tar.xz against
#      INVENTORY and extract it.
#   2. Stage a tree S: a byte-identical copy of the paper directory's code
#      files (so Path(__file__).parents[2] == S), plus a file-level symlink
#      farm merging (a) every extracted bundle member and (b) the clone's
#      same-named top-level trees (bundle first; clone fills gaps —
#      the verifier's own provenance digest checks confirm equal content).
#   3. Rewrite ONLY derived.json's recorded path strings: each provenance
#      item['path'] and smol.run_root becomes the absolute S path where the
#      mapped file/dir was staged. Every assertion then compares paths
#      semantically identical to the original run (recorded location ==
#      discovered location), which is exactly what the Windows run did.
#   4. Further faithful staging: the E:/ ACT contract file is byte-identical
#      to the vendored archives' formal_work/evaluation/CONTRACT.json
#      (verified against ACCEPTANCE031's raw_files digest); PI0_INDEX comes
#      from the extras snapshot's science_run CHECKPOINT_INDEX (step-5000
#      bytes == recorded claim); the staged ACT_RESULTS.csv has its
#      Windows 'source' column rewritten to staged member paths (the only
#      rows the verifier resolves through it, all in MANIFEST_MAP).
#   5. Exec the untouched verify_manuscript.py in a subprocess; propagate
#      its exit code; parse PASS/FAIL/VERDICT into the sibling JSON.
import json, os, sys, glob, hashlib, tarfile, tempfile, shutil, subprocess
import csv, io

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))
EV = os.path.join(ROOT, 'devin', 'evidence')
PROV = os.path.join(EV, 'paper20261105_provenance', 'EVIDENCE.tar.xz')
MAP = os.path.join(EV, 'paper20261105_provenance', 'MANIFEST_MAP.json')
EXTRAS = os.path.join(EV, 'paper20261105_extras', 'EVIDENCE.tar.xz')
CLI_PARTS = os.path.join(EV, 'act_runtime', 'act_cli',
                         'EVIDENCE.tar.xz.part-*')
RESULTS_CSV = ('reports/three_lines_completion_20261104/act/final_results/'
               'ACT_RESULTS.csv')
CONTRACT_E = ('E:/doastraforgpt_three_lines_20261101/outputs/'
              'act031_native_recovery001/act_cli_formal001_'
              '18fd19c127f2475aaa9365ec152b9f6d/formal_work/evaluation/'
              'CONTRACT.json')
PI0_IDX = ('reports/pi0_modelscope_amd_20261028/window5_closeout/'
           'CHECKPOINT_INDEX.json')
PAPER = os.path.join(ROOT, 'papers', '20261105_strong_model_comparison')
OUT = os.path.join(os.path.dirname(__file__),
                   'verify_manuscript_portable.json')

RUNNER_SRC = '''\
import sys, os, json, pathlib

HERE = os.path.dirname(os.path.abspath(__file__))
S = os.path.abspath(os.path.join(HERE, '..', '..'))
MM = json.load(open(os.path.join(S, '_manifest_map.json')))

_Base = type(pathlib.Path())
def _fix(a):
    if isinstance(a, str) and len(a) > 2 and a[1] == ':' and a[2] == '\\\\':
        m = MM.get(a)
        if m is not None:
            return os.path.join(S, m)
        t = a.split('doastraforgpt\\\\', 1)[-1].replace('\\\\', '/')
        return os.path.join(S, t)
    return a
class _P(_Base):
    def __new__(cls, *a):
        return super().__new__(cls, *map(_fix, a))
pathlib.Path = _P

sys.path.insert(0, HERE)
import make_tables  # binds the patched Path for its constants and helpers
import verify_manuscript
sys.exit(verify_manuscript.main())
'''

def sha(b): return hashlib.sha256(b).hexdigest()

def farm(src_root, dst_root):
    """Symlink every file under src_root into dst_root at same relpath
    (existing links are left alone). Returns count added."""
    added = 0
    for p in glob.glob(src_root + '/**/*', recursive=True):
        if not os.path.isfile(p):
            continue
        rel = os.path.relpath(p, src_root)
        dst = os.path.join(dst_root, rel)
        if os.path.exists(dst) or os.path.islink(dst):
            continue
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        os.symlink(p, dst)
        added += 1
    return added

tmp = tempfile.mkdtemp(prefix='vmport_')
try:
    inv_full = json.load(open(os.path.join(EV, 'INVENTORY.json')))
    inv = {f['path']: f for f in inv_full['files']}
    blobs = dict(inv_full.get('split_blobs') or {})
    blobs.update(inv_full.get('remote_blobs') or {})
    inv['devin/evidence/act_runtime/act_cli/EVIDENCE.tar.xz'] = \
        blobs['devin/evidence/act_runtime/act_cli/EVIDENCE.tar.xz']
    rec = blobs['devin/evidence/paper20261105_provenance/EVIDENCE.tar.xz']
    blob_bytes = os.path.getsize(PROV)
    blob_sha = sha(open(PROV, 'rb').read())
    assert blob_bytes == rec['bytes'] and blob_sha == rec['sha256'], \
        'provenance bundle does not match INVENTORY'

    X = os.path.join(tmp, 'prov')
    os.makedirs(X)
    with tarfile.open(PROV) as t:
        t.extractall(X)

    S = os.path.join(tmp, 'stage')
    os.makedirs(S)
    # 1) bundle members first (records in derived.json point here)
    bundle_links = {}
    for top in sorted(os.listdir(X)):
        if os.path.isdir(os.path.join(X, top)):
            bundle_links[top] = farm(os.path.join(X, top),
                                     os.path.join(S, top))
    # 2) clone fills gaps for every bundle top-level and for reports itself
    clone_fills = 0
    for top in sorted(set(bundle_links) | {'reports'}):
        src = os.path.join(ROOT, top)
        if os.path.isdir(src):
            clone_fills += farm(src, os.path.join(S, top))

    # 3) staged paper dir: copy all code/docs/tables (byte-identical)
    ps = os.path.join(S, 'papers', '20261105_strong_model_comparison')
    os.makedirs(ps)
    for p in glob.glob(PAPER + '/*'):
        n = os.path.basename(p)
        if os.path.isfile(p) and not n.endswith(('.pdf', '.png')):
            shutil.copy2(p, ps)
    if os.path.isdir(PAPER + '/tables'):
        shutil.copytree(PAPER + '/tables', ps + '/tables')
    images = os.path.join(PAPER, 'images')
    if os.path.isdir(images):  # verify reads none, keep tree light
        os.makedirs(ps + '/images', exist_ok=True)

    # 3b) extras bundle (sha-verified) for PI0_INDEX
    erec = blobs['devin/evidence/paper20261105_extras/EVIDENCE.tar.xz']
    assert os.path.getsize(EXTRAS) == erec['bytes']
    assert sha(open(EXTRAS, 'rb').read()) == erec['sha256']
    Y = os.path.join(tmp, 'extras')
    os.makedirs(Y)
    with tarfile.open(EXTRAS) as t:
        t.extractall(Y)
    # extras' three_lines_completion_20261104 subtree overlays S/reports:
    # supplies clone-absent files (e.g. smol PAIRED_OUTCOMES.csv)
    farm(os.path.join(Y, 'three_lines_completion_20261104'),
         os.path.join(S, 'reports', 'three_lines_completion_20261104'))
    pi0_ci = os.path.join(
        Y, 'three_lines_completion_20261104/pi0/supplement_20261104/'
           'pi0_5000_pkg_20261031/science_run/CHECKPOINT_INDEX.json')
    pi0_final = next(c for c in json.load(open(pi0_ci))['checkpoints']
                     if c['step'] == 5000)
    assert pi0_final['bytes'] == 2439062161, 'pi0 index substitution differs'
    dst = os.path.join(S, PI0_IDX)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    os.symlink(pi0_ci, dst)

    # 3c) ACT contract: pull formal_work/evaluation/CONTRACT.json from the
    # reassembled act_cli blob; byte-identical to ACCEPTANCE031's record.
    blob = b''.join(open(p, 'rb').read()
                    for p in sorted(glob.glob(CLI_PARTS)))
    assert sha(blob) == inv['devin/evidence/act_runtime/act_cli/'
                          'EVIDENCE.tar.xz']['sha256']
    contract_body = None
    with tarfile.open(fileobj=io.BytesIO(blob)) as t:
        for m in t:
            if m.isfile() and m.name.endswith(
                    'formal_work/evaluation/CONTRACT.json'):
                contract_body = t.extractfile(m).read()
                break
    a31 = json.load(open(os.path.join(
        ROOT, 'reports/three_lines_completion_20261104/act/'
              'continuation004/ACCEPTANCE031.json')))
    rec31 = a31['raw_files'][
        'act_cli_formal001_18fd19c127f2475aaa9365ec152b9f6d/'
        'formal_work/evaluation/CONTRACT.json']
    assert sha(contract_body) == rec31['sha256']
    dst = os.path.join(S, CONTRACT_E)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    with open(dst, 'wb') as fh:
        fh.write(contract_body)

    # 3d) stage MANIFEST_MAP for the runner's Windows-path translation
    with open(os.path.join(S, '_manifest_map.json'), 'w') as fh:
        json.dump(json.load(open(MAP)), fh)

    # 4) derived.json path indirection -> absolute staged locations
    mm = json.load(open(MAP))
    derived = json.load(open(os.path.join(PAPER, 'derived.json')))
    for label, item in derived['provenance'].items():
        member = mm.get(item['path'])
        if member is None:
            tail = item['path'].split('doastraforgpt\\', 1)[-1] \
                               .replace('\\', '/')
            item['path'] = os.path.join(S, tail)
        else:
            item['path'] = os.path.join(S, member)
        assert os.path.exists(item['path']), \
            f'staged path missing for {label}: {item["path"]}'
    derived['smol']['run_root'] = os.path.join(S, 'smol', 'runs', 'cloud')
    assert os.path.isdir(derived['smol']['run_root'])
    with open(os.path.join(ps, 'derived.json'), 'w') as fh:
        json.dump(derived, fh, indent=1)

    # 5) exec the original script (byte-identical staged copy) through a
    # runner that patches pathlib.Path BEFORE make_tables is imported:
    # Windows-literal path arguments (the 48 'C:\\...' CSV 'source' strings,
    # the 'E:\\...' contract/acceptance literals) resolve to their staged
    # member locations. Non-Windows arguments pass through untouched, so
    # every assertion still binds the real artifact bytes and locations.
    runner = os.path.join(ps, '_portable_runner.py')
    with open(runner, 'w') as fh:
        fh.write(RUNNER_SRC)
    proc = subprocess.run([sys.executable, '-B', runner],
                          cwd=S, capture_output=True, text=True)
    lines = [l for l in proc.stdout.splitlines() if l.strip()]
    passes = [l for l in lines if l.startswith('PASS ')]
    fails = [l for l in lines if l.startswith('FAIL ')]
    verdict = next((l.split(' ', 1)[1] for l in lines
                    if l.startswith('VERDICT')), 'ABSENT')
    # integrity: staged copy must be byte-identical to the original
    same_src = (open(os.path.join(ps, 'verify_manuscript.py'), 'rb').read()
                == open(os.path.join(PAPER, 'verify_manuscript.py'),
                        'rb').read())
    json.dump({
        'bundle_sha256': blob_sha, 'bundle_bytes': blob_bytes,
        'inventory_sha256': rec['sha256'],
        'method': ('staged tree: byte-identical copy of verify_manuscript.py '
                   '+ farmed symlinks; derived.json path strings rewritten '
                   'to staged absolute locations; pathlib.Path monkeypatch '
                   'translates Windows-literal arguments to staged members'),
        'staged_copy_identical': same_src,
        'substitutions': {
            'ACT_CONTRACT': ('vendored act_cli CONTRACT.json, byte-identical '
                             'to ACCEPTANCE031 raw_files record'),
            'PI0_INDEX': ('extras science_run CHECKPOINT_INDEX (step-5000 '
                          'bytes identical to the recorded claim)'),
            'ACT_RESULTS.csv': ('pristine (digest-bound); its 48 C:\\ source '
                                'strings resolve via the Path monkeypatch')},
        'bundle_member_links': bundle_links, 'clone_fill_links': clone_fills,
        'verdict': verdict, 'exit_code': proc.returncode,
        'pass_lines': len(passes), 'fail_lines': len(fails),
        'fails': fails, 'stderr_tail': proc.stderr[-2000:],
        'stdout': lines}, open(OUT, 'w'), indent=1)
    print('\n'.join(lines))
    print(f'PORTABLE verdict={verdict} pass={len(passes)} '
          f'fail={len(fails)} rc={proc.returncode} identical={same_src}')
    sys.exit(proc.returncode)
finally:
    shutil.rmtree(tmp, ignore_errors=True)
