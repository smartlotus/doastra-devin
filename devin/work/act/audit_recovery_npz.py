#!/usr/bin/env python3
# devin/work/act/audit_recovery_npz.py — pkg11-b: consume the vendored
# RECOVERY_NPZ.tar.gz (480 pinned recovery-unit npz) and the
# paper20261105_extras snapshot (443 files: smol/pi0/root subtrees +
# recovery351 docs).
# stdlib only; writes sibling JSON; exit 0 = PASS.
import json, os, sys, csv, glob, hashlib, tarfile, tempfile, shutil, collections

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))
EV = os.path.join(ROOT, 'devin', 'evidence')
NPZ = os.path.join(EV, 'act_runtime', 'recovery_npz', 'RECOVERY_NPZ.tar.gz')
EXTRAS = os.path.join(EV, 'paper20261105_extras', 'EVIDENCE.tar.xz')
NUM = os.path.join(ROOT, 'papers', '20261031_component_attainment_rss2027',
                  'numerical')
OUT = os.path.join(os.path.dirname(__file__), 'audit_recovery_npz.json')

results = []
def check(name, actual, expected, detail=''):
    results.append({'check': name, 'pass': actual == expected,
                    'actual': actual, 'expected': expected,
                    'detail': detail})
def skip(name, why):
    results.append({'check': name, 'pass': None, 'not_recomputable': why})
def sha(b): return hashlib.sha256(b).hexdigest()
def shaf(p): return sha(open(p, 'rb').read())

tmp = tempfile.mkdtemp(prefix='rnpz_')
try:
    inv = {f['path']: f for f in json.load(
        open(os.path.join(EV, 'INVENTORY.json')))['files']}

    # ---------- RECOVERY_NPZ bundle ----------
    rec = inv['act_runtime/recovery_npz/RECOVERY_NPZ.tar.gz']
    check('RECOVERY_NPZ bytes', os.path.getsize(NPZ), rec['bytes'])
    check('RECOVERY_NPZ sha256', shaf(NPZ), rec['sha256'])
    ext = {f['path']: f for f in json.load(
        open(os.path.join(EV, 'EXTERNAL_INPUTS.json')))['files']
        if f.get('group') == 'recovery'}
    check('recovery pins in EXTERNAL_INPUTS', len(ext), 480)

    X = os.path.join(tmp, 'x')
    os.makedirs(X)
    with tarfile.open(NPZ) as t:
        names = t.getnames()
        check('RECOVERY_NPZ members', len(names), 480)
        member_ok = 0
        for n in names:
            if not n.endswith('.npz'):
                continue
            data = t.extractfile(n).read()
            pin = ext.get(n)
            if pin and len(data) == pin['bytes'] and sha(data) == pin['sha256']:
                member_ok += 1
    check('members == pinned path+bytes+sha256', member_ok, 480,
          'every tar member verified byte+digest against its '
          'EXTERNAL_INPUTS recovery pin')

    # ---------- bind to recovery rows ----------
    rows = list(csv.DictReader(open(os.path.join(
        NUM, 'temporal_events.csv'))))
    stems = {n.split('/')[-1][:-4] for n in names}
    rec_rows = [r for r in rows if r['study'] in ('F3', 'Step4')]
    check('F3+Step4 recovery rows', len(rec_rows), 480)
    pair_ok = sum(
        any(r['receipt'] == n[:-4] + '.json' for n in names) for r in rec_rows)
    check('row receipt == member path (.json sibling)', pair_ok, 480)
    # study-dir <-> study-name consistency
    study_map = collections.Counter()
    model_map = collections.Counter()
    for r in rec_rows:
        parts = r['receipt'].split('/')
        study_map[(r['study'], parts[1])] += 1
        model_map[(r['model'], parts[2])] += 1
    check('study dir mapping', dict(study_map) == {
        ('F3', 'ensemble_split_20261010'): 240,
        ('Step4', 'pool_confirmation_20261011'): 240}, True,
        str(dict(study_map)))
    check('model dir mapping', dict(model_map) == {
        ('6101', 'model_6101'): 240, ('6102', 'model_6102'): 240}, True,
        str(dict(model_map)))
    arms = collections.Counter(
        (r['study'], r['model'], r['arm']) for r in rec_rows)
    check('arm cell sizes', all(v == 40 for v in arms.values()), True)
    check('arm cells', len(arms), 12)

    # ---------- extras bundle ----------
    erec = inv['paper20261105_extras/EVIDENCE.tar.xz']
    check('extras bytes', os.path.getsize(EXTRAS), erec['bytes'])
    check('extras sha256', shaf(EXTRAS), erec['sha256'])
    Y = os.path.join(tmp, 'y')
    os.makedirs(Y)
    with tarfile.open(EXTRAS) as t:
        members = [m for m in t.getmembers() if m.isfile()]
        check('extras file members', len(members), 443)
        t.extractall(Y)
    relfiles = [os.path.relpath(p, Y) for p in
                glob.glob(Y + '/**/*', recursive=True) if os.path.isfile(p)]
    tops = collections.Counter(r.split('/')[0] for r in relfiles)
    check('extras top-level groups', sorted(tops),
          ['recovery351', 'recovery351_research',
           'three_lines_completion_20261104'])
    check('extras 20261104 subtrees',
          sorted(os.listdir(Y + '/three_lines_completion_20261104')),
          ['pi0', 'root', 'smol'])

    # ---------- pi0 CHECKPOINT_INDEX ----------
    ci = json.load(open(
        Y + '/three_lines_completion_20261104/pi0/supplement_20261104/'
            'pi0_5000_pkg_20261031/science_run/CHECKPOINT_INDEX.json'))
    check('pi0 index checkpoints', len(ci['checkpoints']), 8)
    check('pi0 index steps == schedule',
          [c['step'] for c in ci['checkpoints']], ci['schedule'])
    check('pi0 all committed',
          sorted({c['status'] for c in ci['checkpoints']}),
          ['COMMITTED'])
    check('pi0 readback tier uniform',
          sorted({c['tier'] for c in ci['checkpoints']}),
          ['PROVIDER_API_FULL_BYTE_SHA256_READBACK'])
    check('pi0 step4000 present (NOT_RUN in evals)',
          any(c['step'] == 4000 for c in ci['checkpoints']), True)
    check('pi0 bytes monotone',
          [c['bytes'] for c in ci['checkpoints']],
          sorted(c['bytes'] for c in ci['checkpoints']))
    derived = json.load(open(os.path.join(
        ROOT, 'papers/20261105_strong_model_comparison/derived.json')))
    check('pi0 derived updates == max step',
          derived['pi0']['updates'], max(c['step'] for c in ci['checkpoints']))

    # ---------- extras overlap with clone: byte-identical ----------
    overlap = same = 0
    for p in glob.glob(Y + '/**/*', recursive=True):
        if not os.path.isfile(p):
            continue
        rel = os.path.relpath(p, Y)
        for cand in (os.path.join(ROOT, 'reports', rel),
                     os.path.join(ROOT, rel),
                     os.path.join(ROOT, 'research',
                                  'act_continuation_20261027', rel)):
            if os.path.exists(cand):
                overlap += 1
                same += open(cand, 'rb').read() == open(p, 'rb').read()
                break
    check('extras files overlapping clone are byte-identical',
          (overlap, same), (overlap, overlap) if overlap else (0, 0),
          f'{same}/{overlap}')

    skip('RECOVERY_NPZ array-level statistics',
         'npz are zip/.npy payloads; content statistics beyond digest '
         'binding out of scope')
    skip('recovery351 doc semantics',
         'docs inventoried; prose content not machine-checked')

    fails = [r for r in results if r['pass'] is False]
    nrs = [r for r in results if r['pass'] is None]
    passed = [r for r in results if r['pass'] is True]
    json.dump({'checks': len(passed) + len(fails), 'passed': len(passed),
               'failures': len(fails), 'not_recomputable': len(nrs),
               'results': results}, open(OUT, 'w'), indent=1)
    print(json.dumps({'checks': len(passed) + len(fails),
                      'failures': len(fails),
                      'not_recomputable': len(nrs)}))
    for f in fails[:20]:
        print('FAIL:', f['check'], f['actual'], '!=', f['expected'])
    sys.exit(0 if not fails else 1)
finally:
    shutil.rmtree(tmp, ignore_errors=True)
