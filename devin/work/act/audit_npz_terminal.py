#!/usr/bin/env python3
# devin/work/act/audit_npz_terminal.py — pkg10 offline audit consuming the
# vendored NPZ.tar.gz (244 per-episode pixel bundles) plus content-level
# checks of FORMAL_TERMINAL.tar, BOOTSTRAP.log, MODEL_LOAD_EVENTS and the
# meta JSON (CLI_RESTORE/LIFECYCLE/ENTRY_EXIT/ADMISSION/NATIVE_TERMINAL).
# stdlib only; writes sibling JSON.
import json, glob, os, sys, hashlib, tarfile, gzip, tempfile, shutil

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))
ACTD = os.path.join(ROOT, 'reports', 'three_lines_completion_20261104', 'act')
CLID = os.path.join(ROOT, 'devin', 'evidence', 'act_runtime', 'act_cli')
INV = os.path.join(ROOT, 'devin', 'evidence', 'INVENTORY.json')
OUT = os.path.join(os.path.dirname(__file__), 'audit_npz_terminal.json')

results = []
def check(name, actual, expected, detail=''):
    ok = actual == expected
    results.append({'check': name, 'pass': ok, 'actual': actual,
                    'expected': expected, 'detail': detail})
    return ok

def skip(name, why):
    results.append({'check': name, 'pass': None, 'not_recomputable': why})

def sha(b): return hashlib.sha256(b).hexdigest()
def shaf(p): return sha(open(p, 'rb').read())
def load(p): return json.load(open(p))

tmp = tempfile.mkdtemp(prefix='actnpz_')
try:
    inv = load(INV)
    inv_files = {f['path']: f for f in inv['files']}

    # ---------- NPZ bundle ----------
    npz_rec = inv_files['devin/evidence/act_runtime/act_cli/NPZ.tar.gz']
    npz_path = os.path.join(CLID, 'NPZ.tar.gz')
    check('NPZ.tar.gz bytes', os.path.getsize(npz_path), npz_rec['bytes'])
    check('NPZ.tar.gz sha256', shaf(npz_path), npz_rec['sha256'])

    X = os.path.join(tmp, 'x')
    os.makedirs(X)
    with tarfile.open(npz_path) as t:
        t.extractall(X)
    npz_files = sorted(glob.glob(os.path.join(X, '*', '*', 'formal_work',
                                              'evaluation', 'episodes', '*',
                                              '*.npz')))
    check('npz files extracted', len(npz_files), 244)

    # ---------- EVIDENCE reassembly ----------
    rec = inv['split_blobs'][
        'devin/evidence/act_runtime/act_cli/EVIDENCE.tar.xz']
    parts = sorted(glob.glob(os.path.join(CLID, 'EVIDENCE.tar.xz.part-*')))
    blob = b''.join(open(p, 'rb').read() for p in parts)
    check('evidence reassembled sha256', sha(blob), rec['sha256'])
    with tarfile.open(fileobj=__import__('io').BytesIO(blob)) as t:
        t.extractall(X)
    arcs = sorted(glob.glob(os.path.join(X, '*', 'act_cli_formal001_*')))
    check('archives extracted', len(arcs), 8)

    # ---------- references ----------
    accs = {}
    for f in glob.glob(os.path.join(ACTD, '**', 'ACCEPTANCE0*.json'),
                       recursive=True) + [os.path.join(ACTD, 'ACCEPTANCE029.json')]:
        if os.path.isfile(f):
            accs[os.path.basename(f)[:13]] = (f, load(f))

    def npy_payload(b):
        i = b.index(b'\n', 10)
        hdr = __import__('ast').literal_eval(b[10:i].decode().strip())
        return hdr, b[i + 1:]

    bsizes = []
    for ar in arcs:
        d = os.path.basename(ar)
        nb = d.split('_')[-1]
        accf, acc = next(v for k, v in accs.items() if any(
            kk.startswith(d + '/') for kk in v[1]['raw_files']))
        tag = accf.rsplit('/', 1)[-1][:13]
        eps = sorted(glob.glob(os.path.join(
            ar, 'formal_work/evaluation/episodes/*')))

        # ---------- content-level meta ----------
        bsizes.append(os.path.getsize(os.path.join(ar, 'BOOTSTRAP.log')))
        check(f'{tag} BOOTSTRAP.log present',
              os.path.exists(os.path.join(ar, 'BOOTSTRAP.log')), True,
              f'{bsizes[-1]} bytes')
        ee = load(os.path.join(ar, 'ENTRY_EXIT.json'))
        check(f'{tag} ENTRY_EXIT uuid', ee['notebook_uuid'].replace('-', ''),
              nb)
        check(f'{tag} ENTRY_EXIT terminal written',
              ee['formal_terminal_written'], True)
        check(f'{tag} ENTRY_EXIT error_type', ee['error_type'], None)
        adm = load(os.path.join(ar, 'ADMISSION.json'))
        check(f'{tag} ADMISSION uuid matches dirname',
              adm['notebook_uuid'].replace('-', ''), nb)
        check(f'{tag} ADMISSION scope', (
            adm['scope']['automatic_replay'],
            adm['scope']['max_formal_episodes'],
            adm['scope']['optimizer_updates']), (False, 16, 0))
        lc = load(os.path.join(ar, 'LIFECYCLE.json'))
        check(f'{tag} LIFECYCLE main_returncode', lc['main_returncode'], 0)
        cli = load(os.path.join(ar, 'CLI_RESTORE.json'))
        check(f'{tag} CLI_RESTORE calls at boot',
              cli['environment']['native_calls'], 0)

        # ---------- MODEL_LOAD_EVENTS ----------
        mle = [json.loads(l) for l in open(
            os.path.join(ar, 'MODEL_LOAD_EVENTS.jsonl'))]
        entered = [l for l in mle if l['kind'] == 'model_load_entered']
        returned = [l for l in mle
                    if l['kind'] == 'strict_model_load_returned']
        check(f'{tag} model load entered==returned', len(entered),
              len(returned))
        ep_models = set()
        for e in eps:
            res = load(os.path.join(e, 'RESULT.json'))
            ep_models.add((res['model_id'],
                           res['identity']['checkpoint_sha256']))
        loaded = {(l['value']['model_id'], l['value']['checkpoint_sha256'])
                  for l in returned}
        check(f'{tag} loaded models == episode models', loaded == ep_models,
              True)
        check(f'{tag} counts terminal', mle[-1]['counts'],
              {'model_load_entered': len(entered),
               'strict_model_load_returned': len(returned)})

        # ---------- FORMAL_TERMINAL.tar ----------
        ft = os.path.join(ar, 'FORMAL_TERMINAL.tar')
        nt = load(os.path.join(ar, 'NATIVE_TERMINAL.json'))
        fb = open(ft, 'rb').read()
        check(f'{tag} NATIVE_TERMINAL binds FORMAL_TERMINAL',
              (nt['archive']['sha256'], nt['archive']['bytes']),
              (sha(fb), len(fb)))
        with tarfile.open(ft) as t:
            names = [m for m in t.getmembers() if m.isfile()]
            member_ok = unresolved = 0
            for m in names:
                cands = [os.path.join(ar, m.name),
                         os.path.join(ar, 'formal_work', m.name),
                         os.path.join(ar, 'formal_work',
                                      m.name.replace('work/', '', 1))]
                hit = next((c for c in cands if os.path.exists(c)), None)
                if hit is None:
                    unresolved += 1
                else:
                    member_ok += (t.extractfile(m).read() ==
                                  open(hit, 'rb').read())
        check(f'{tag} terminal members resolved', unresolved, 0)
        check(f'{tag} terminal members byte-identical', member_ok,
              len(names))

        # ---------- per-episode npz ----------
        for e in eps:
            res = load(os.path.join(e, 'RESULT.json'))
            nc = load(os.path.join(e, 'NATIVE_COMMIT.json'))
            rid = res['id']
            for fn in ('INITIAL_PIXELS.npz', 'PIXELS.npz'):
                fp = os.path.join(e, fn)
                check(f'{rid} {fn} present', os.path.exists(fp), True)
                check(f'{rid} {fn} NC digest', shaf(fp),
                      nc['files'][fn])
                rkey = d + '/' + 'formal_work/evaluation/episodes/' + \
                    os.path.basename(e) + '/' + fn
                check(f'{rid} {fn} acceptance digest', shaf(fp),
                      acc['raw_files'][rkey]['sha256'])
            import zipfile
            zi = zipfile.ZipFile(os.path.join(e, 'INITIAL_PIXELS.npz'))
            zp = zipfile.ZipFile(os.path.join(e, 'PIXELS.npz'))
            check(f'{rid} INITIAL_PIXELS members', sorted(zi.namelist()),
                  sorted(['cam_side.npy', 'cam_top.npy']))
            check(f'{rid} PIXELS members', sorted(zp.namelist()),
                  sorted(['initial_cam_top.npy', 'initial_cam_side.npy',
                          'final_cam_top.npy', 'final_cam_side.npy']))
            check(f'{rid} PIXELS.init == INITIAL_PIXELS', all(
                zi.read(n) == zp.read('initial_' + n)
                for n in zi.namelist()), True)
            hdrs = set()
            for n in zi.namelist():
                h, _ = npy_payload(zi.read(n))
                hdrs.add((h['descr'], h['shape'], h['fortran_order']))
            check(f'{rid} npy header signature',
                  sorted(hdrs) == [('|u1', (224, 224, 3), False)],
                  True, str(sorted(hdrs)))
            payload = b''.join(npy_payload(zi.read(n))[1]
                               for n in zi.namelist())
            check(f'{rid} initial_pixels_sha256 (payload concat)',
                  sha(payload), res['initial_pixels_sha256'])
            init = load(os.path.join(e, 'INITIAL.json'))
            check(f'{rid} initial_sha256 (canonical json)',
                  sha(json.dumps(init, sort_keys=True).encode()),
                  res['initial_sha256'])

        # OPEN bindings
        for e in eps:
            res = load(os.path.join(e, 'RESULT.json'))
            o = load(os.path.join(e, 'OPEN.json'))
            on = load(os.path.join(e, 'OPEN_NATIVE.json'))
            rid = res['id']
            check(f'{rid} OPEN unit/contract',
                  (o['unit'], o['contract_sha256'], o['status']),
                  (rid, acc['contract_sha256'], 'OPEN'))
            check(f'{rid} OPEN_NATIVE binds OPEN', on['sha256'],
                  shaf(os.path.join(e, 'OPEN.json')))
            check(f'{rid} OPEN_NATIVE unit', on['unit'], rid)

    check('BOOTSTRAP.log uniformly empty (all 8 archives)', bsizes,
          [0] * 8)

    # ---------- history terminal.tar.bin ↔ archives 055-058 ----------
    hist = glob.glob(os.path.join(X, '*', 'ACT_HISTORY.tar.gz.bin'))
    pack = gzip.open(hist[0], 'rb').read()
    body = pack.split(b'\n', 1)[1]
    dec = json.JSONDecoder()
    i = 1
    entries = []
    while True:
        while body[i:i + 1] in b' \n,':
            i += 1
        if body[i:i + 1] == b']':
            break
        o, en = dec.raw_decode(body[i:i + 400].decode('utf-8'))
        entries.append(o)
        i += en
    i += 1
    if body[i:i + 1] == b'\n':
        i += 1
    off = i
    term = {}
    for x in entries:
        bb = body[off:off + x['bytes']]
        off += x['bytes']
        if x['path'].endswith('terminal.tar.bin'):
            term[x['path'].split('/')[1]] = sha(bb)
    # each archive 055-058's FORMAL_TERMINAL should match its batch's bin
    matched = 0
    for ar in arcs:
        d = os.path.basename(ar)
        accf, acc = next(v for k, v in accs.items() if any(
            kk.startswith(d + '/') for kk in v[1]['raw_files']))
        n = accf.rsplit('/', 1)[-1][10:13]
        if n in term:
            matched += (shaf(os.path.join(ar, 'FORMAL_TERMINAL.tar'))
                        == term[n])
    check('history terminal.tar.bin == FORMAL_TERMINAL (055-058)',
          matched, 4)

    skip('BOOTSTRAP.log line-level audit', 'presence+size verified')
    skip('EVENTS.jsonl / NEURAL_EVENTS.jsonl event semantics',
         'digests verified via NC.files/raw_files; per-event decode out '
         'of scope')
    skip('qualification/ internals',
         'digests verified via raw_files; native qualification semantics '
         'out of scope')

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
