#!/usr/bin/env python3
# devin/work/act/audit_receipts_claims.py — pkg9 offline audit of the vendored
# ACT runtime archives (act_055-062, 122 episode receipts) and the
# ACT_NATIVE_HISTORY pack inside act_059, against the ledger, SCIENCE
# aggregates and ACCEPTANCE receipts.  stdlib only; writes sibling JSON.
import json, csv, glob, os, sys, math, hashlib, tarfile, gzip, tempfile, shutil

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))
ACTD = os.path.join(ROOT, 'reports', 'three_lines_completion_20261104', 'act')
PARTS = os.path.join(ROOT, 'devin', 'evidence', 'act_runtime', 'act_cli',
                    'EVIDENCE.tar.xz.part-*')
INV = os.path.join(ROOT, 'devin', 'evidence', 'INVENTORY.json')
OUT = os.path.join(os.path.dirname(__file__), 'audit_receipts_claims.json')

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

# ---------- reassemble + extract ----------
tmp = tempfile.mkdtemp(prefix='actreceipts_')
try:
    inv = load(INV)
    rec = inv['split_blobs'][
        'devin/evidence/act_runtime/act_cli/EVIDENCE.tar.xz']
    parts = sorted(glob.glob(PARTS))
    check('split parts present', len(parts), rec['parts'])
    blob = b''.join(open(p, 'rb').read() for p in parts)
    check('reassembled bytes', len(blob), rec['bytes'])
    check('reassembled sha256', sha(blob), rec['sha256'])
    X = os.path.join(tmp, 'x')
    with tarfile.open(fileobj=__import__('io').BytesIO(blob)) as t:
        t.extractall(X)

    arcs = sorted(glob.glob(os.path.join(X, '*', 'act_cli_formal001_*')))
    check('archives extracted', len(arcs), 8)

    # ---------- ledger + acceptance + science ----------
    act = {r['id']: r for r in csv.DictReader(
        open(os.path.join(ACTD, 'final_results', 'ACT_RESULTS.csv')))}
    accs = {}
    for f in glob.glob(os.path.join(ACTD, '**', 'ACCEPTANCE0*.json'),
                       recursive=True) + [os.path.join(ACTD, 'ACCEPTANCE029.json')]:
        if os.path.isfile(f):
            accs[os.path.basename(f)[:13]] = (f, load(f))
    sci_by_dir = {}
    for f in glob.glob(os.path.join(ACTD, 'continuation*', 'SCIENCE0*.json')):
        d = os.path.dirname(f)
        sci_by_dir.setdefault(d, {})
        for nr in load(f)['new_results']:
            sci_by_dir[d][nr['id']] = nr

    # ---------- per-archive ----------
    covered_accs, all_ids, npz_missing = set(), set(), 0
    for ar in arcs:
        d = os.path.basename(ar)
        nb = d.split('_')[-1]
        hit = [k for k, (f, a) in accs.items()
               if any(kk.startswith(d + '/') for kk in a['raw_files'])]
        check(f'archive {nb} maps to exactly one acceptance', len(hit), 1)
        accf, acc = accs[hit[0]]
        covered_accs.add(hit[0])
        tag = hit[0]
        sci = sci_by_dir.get(os.path.dirname(accf), {})

        # scope / native_terminal / model loads
        check(f'{tag} scope sha256',
              shaf(os.path.join(ar, 'FORMAL_SCOPE.json')),
              acc['scope']['sha256'])
        check(f'{tag} native_terminal sha256',
              shaf(os.path.join(ar, 'NATIVE_TERMINAL.json')),
              acc['native_terminal']['sha256'])
        check(f'{tag} scope bytes',
              os.path.getsize(os.path.join(ar, 'FORMAL_SCOPE.json')),
              acc['scope']['bytes'])

        # raw_files fidelity
        ok_f = miss_npz = miss_other = 0
        topdir = os.path.dirname(ar)
        for path, meta in acc['raw_files'].items():
            fp = os.path.join(topdir, path)
            if not os.path.exists(fp):
                if path.endswith('.npz'):
                    miss_npz += 1
                else:
                    miss_other += 1
                continue
            b = open(fp, 'rb').read()
            if len(b) == meta['bytes'] and sha(b) == meta['sha256']:
                ok_f += 1
            else:
                results.append({'check': f'{tag} file {path}', 'pass': False,
                                'actual': sha(b)[:16],
                                'expected': meta['sha256'][:16]})
        check(f'{tag} raw_files verified', ok_f,
              len(acc['raw_files']) - miss_npz)
        check(f'{tag} missing files are npz only', miss_other, 0)
        npz_missing += miss_npz

        eps = sorted(glob.glob(os.path.join(
            ar, 'formal_work/evaluation/episodes/*')))
        check(f'{tag} episode count', len(eps),
              16 if tag != 'ACCEPTANCE062' else 10)

        contract = load(os.path.join(ar, 'formal_work/evaluation/CONTRACT.json'))
        check(f'{tag} contract sha chain',
              load(os.path.join(eps[0], 'NATIVE_COMMIT.json'))[
                  'contract_sha256'], acc['contract_sha256'])
        rec351 = load(os.path.join(
            ar, 'formal_work/evaluation/RECOVERY351.json'))
        check(f'{tag} RECOVERY351 fields',
              sorted(rec351), ['inheritance_sha256', 'scope_sha256'])

        sel = set(load(os.path.join(ar, 'BATCH_TIMING.json'))['selected'])
        ids = set()
        # ---------- per-episode ----------
        for e in eps:
            res = load(os.path.join(e, 'RESULT.json'))
            rn = load(os.path.join(e, 'RESULT_NATIVE.json'))
            nc = load(os.path.join(e, 'NATIVE_COMMIT.json'))
            tr = load(os.path.join(e, 'TRAJECTORY.json'))
            rid = res['id']
            ids.add(rid)
            all_ids.add(rid)
            row = act.get(rid)
            s = sci.get(rid)

            # commit internal consistency
            check(f'{rid} NC unit', nc['unit'], rid)
            check(f'{rid} NC outcome', nc['outcome'], res['outcome'])
            check(f'{rid} NC row==RESULT+status',
                  nc['row'] == {**res, 'status': res['outcome']}, True)
            check(f'{rid} NC contract', nc['contract_sha256'],
                  acc['contract_sha256'])
            for fn, dig in nc['files'].items():
                fp = os.path.join(e, fn)
                if fn.endswith('.npz'):
                    if not os.path.exists(fp):
                        continue  # npz excluded by design; digest recorded
                if not os.path.exists(fp):
                    results.append({'check': f'{rid} file {fn} exists',
                                    'pass': False, 'actual': 'absent',
                                    'expected': dig[:16]})
                    continue
                check(f'{rid} NC file {fn}', shaf(fp), dig)
            check(f'{rid} RESULT_NATIVE binds RESULT',
                  rn['sha256'], shaf(os.path.join(e, 'RESULT.json')))
            check(f'{rid} RESULT_NATIVE unit', rn['unit'], rid)
            check(f'{rid} initial_pixels digest recorded',
                  len(res.get('initial_pixels_sha256', '')), 64)

            # ledger
            check(f'{rid} outcome vs ledger', res['outcome'],
                  row['outcome'])
            check(f'{rid} success vs ledger', str(res['success']),
                  row['success'])
            check(f'{rid} controls', res['counters']['control_returned'],
                  int(row['controls']))
            check(f'{rid} physics', res['counters']['physics_returned'],
                  int(row['physics_steps']))
            check(f'{rid} queries', res['counters']['query_returned'],
                  int(row['neural_queries']))
            check(f'{rid} trajectory_available', row['trajectory_available'],
                  'True')
            check(f'{rid} counters identical traj/result',
                  tr['counters'] == res['counters'], True)
            check(f'{rid} traj lengths consistent',
                  (len(tr['states']), len(tr['actions']), len(tr['trace']),
                   res['steps']),
                  (res['steps'] + 1, res['steps'], res['steps'],
                   res['steps']))
            check(f'{rid} truncated vs steps',
                  res.get('truncated'), res['steps'] == 1000)

            # trajectory -> SCIENCE re-derivation
            dxy = [x['dxy'] for x in tr['states']]
            yaw = [abs(math.degrees(x['block_yaw'])) for x in tr['states']]
            mi = min(range(len(dxy)), key=lambda i: dxy[i])
            fh = next((i for i in range(len(dxy))
                       if all(dxy[j] <= 0.015 and yaw[j] <= 5
                              for j in range(i, len(dxy)))), None)
            check(f'{rid} min_dxy_mm', min(dxy) * 1000, s['min_dxy_mm'])
            check(f'{rid} final_dxy_mm', dxy[-1] * 1000, s['final_dxy_mm'])
            check(f'{rid} yaw_at_min', round(yaw[mi], 10),
                  round(s['yaw_at_min_dxy_deg'], 10))
            check(f'{rid} final_yaw', round(yaw[-1], 10),
                  round(s['final_yaw_deg'], 10))
            check(f'{rid} position_ever', min(dxy) <= 0.015,
                  s['position_ever'])
            check(f'{rid} orientation_ever', min(yaw) <= 5,
                  s['orientation_ever'])
            check(f'{rid} first_joint_hit', fh, s['first_joint_hit'])
            check(f'{rid} success==joint', res['success'],
                  fh is not None)
            if res['success']:
                check(f'{rid} steps==first_joint_hit', res['steps'], fh)
            check(f'{rid} SCIENCE outcome', s['outcome'], res['outcome'])
            check(f'{rid} SCIENCE queries', s['queries'],
                  res['counters']['query_returned'])
            check(f'{rid} SCIENCE controls', s['controls'],
                  res['counters']['control_returned'])

        check(f'{tag} BATCH_TIMING.selected == episode ids', sel == ids, True)

    check('acceptances covered',
          sorted(covered_accs),
          [f'ACCEPTANCE0{n}' for n in range(55, 63)])
    check('total covered episode ids', len(all_ids), 122)
    check('all covered ids in ledger', len(all_ids & set(act)), 122)
    check('covered revisions',
          sorted(set(act[i]['native_revision'] for i in all_ids)),
          [str(n) for n in range(55, 63)])
    skip('npz payloads (INITIAL_PIXELS/PIXELS per episode)',
         f'{npz_missing} npz digests recorded in acceptances/commits; '
         'bytes excluded from vendoring by design')
    skip('RECOVERY351 referenced documents',
         'inheritance/scope sha256 refer to recovery-scope documents not '
         'present in the archives')

    # ---------- ACT_HISTORY pack inside act_059 ----------
    hist = glob.glob(os.path.join(X, '*', 'ACT_HISTORY.tar.gz.bin'))
    check('ACT_HISTORY pack present once', len(hist), 1)
    pack = gzip.open(hist[0], 'rb').read()
    check('pack header', pack.split(b'\n', 1)[0].decode(),
          'ACT_NATIVE_HISTORY_PACK_V1')
    body = pack.split(b'\n', 1)[1]
    dec = json.JSONDecoder()
    i = 1  # skip '['
    entries = []
    while True:
        while body[i:i + 1] in b' \n,':
            i += 1
        if body[i:i + 1] == b']':
            break
        o, e = dec.raw_decode(body[i:i + 400].decode('utf-8'))
        entries.append(o)
        i += e
    i += 1
    if body[i:i + 1] == b'\n':
        i += 1
    check('pack manifest entries', len(entries), 120)
    off, n_ok, n_acc = i, 0, 0
    vend = {os.path.basename(f)[10:13]: f
            for f in glob.glob(os.path.join(
                ACTD, '**', 'ACCEPTANCE0*.json'), recursive=True)
            if os.path.isfile(f)}
    vend['029'] = os.path.join(ACTD, 'ACCEPTANCE029.json')
    acc_ok = 0
    blobs, kinds = {}, set()
    for x in entries:
        blob = body[off:off + x['bytes']]
        off += x['bytes']
        ok = (len(blob) == x['bytes'] and sha(blob) == x['sha256'])
        n_ok += ok
        n, kind = x['path'].split('/')[1:]
        kinds.add(kind)
        blobs[x['path']] = blob
        if kind == 'acceptance.json':
            vf = vend.get(n)
            n_acc += 1
            acc_ok += (vf is not None and shaf(vf) == x['sha256'])
    check('pack payload digests', n_ok, 120)
    check('pack acceptance==vendored ACCEPTANCE', acc_ok, n_acc)
    check('pack entry kinds', sorted(kinds),
          ['acceptance.json', 'scope.json', 'terminal.tar.bin',
           'worker.json'])
    check('pack batches', sorted(set(
        int(x['path'].split('/')[1]) for x in entries)),
        list(range(29, 59)))

    # scope.json semantics: qualification cursor + eligible pool
    qseq, elig_cover = 0, 0
    for n in range(29, 59):
        s = json.loads(blobs[f'history/{n:03d}/scope.json'])
        npr = s['native_persistence_revision']
        qseq += (npr['qualification_queries_before'] == 52 + 4 * (n - 29)
                 and npr['qualification_query_cap'] == 4)
    check('scope qualification query cursor sequence', qseq, 30)

    # worker.json semantics: commit ledger per batch
    units_by_batch = {}
    wstat = {'PAUSED_AT_EPISODE_BOUNDARY': 0}
    contract_ok = inh_chain = elig_ok = 0
    inh_prev = 0
    for n in range(29, 59):
        w = json.loads(blobs[f'history/{n:03d}/worker.json'])
        s = json.loads(blobs[f'history/{n:03d}/scope.json'])
        loc = [c['unit'] if isinstance(c, dict) else c
               for c in w['native_local_commits']]
        new = [c['unit'] if isinstance(c, dict) else c
               for c in w['new_original_commits']]
        inh = w.get('inherited_native_commits', 0)
        inh = len(inh) if isinstance(inh, list) else inh
        inh_chain += (inh == inh_prev)
        inh_prev += len(loc)
        units_by_batch[n] = set(loc) | set(new)
        wstat[w['status']] = wstat.get(w['status'], 0) + 1
        contract_ok += (w['summary']['contract_sha256'] ==
                        'eb8a581f884ffc46fd17104bb66052d80c517e24bbf8c0a4d0'
                        'c7a9513eb91af0')
        elig_ok += (set(loc) <= set(s['eligible']))
    check('worker inherited commit chain', inh_chain, 30)
    check('worker contract_sha256 uniform', contract_ok, 30)
    check('worker local commits inside eligible', elig_ok, 30)
    check('worker status uniform', wstat.get('PAUSED_AT_EPISODE_BOUNDARY'),
          30)
    check('worker denominator', all(
        json.loads(blobs[f'history/{n:03d}/worker.json'])['denominator']
        == 384 for n in range(29, 59)), True)
    check('worker statistics_withheld (2 unresolved UNKNOWNs)', all(
        'two unresolved inherited UNKNOWNs' in
        json.loads(blobs[f'history/{n:03d}/worker.json'])[
            'statistics_withheld'] for n in range(29, 59)), True)
    # ledger mapping: first-seen batch == native_revision for revised rows
    firstseen = {}
    for n in range(29, 59):
        for u in units_by_batch[n]:
            firstseen.setdefault(u, n)
    mism = [(u, firstseen[u], act[u]['native_revision'])
            for u in firstseen if u in act
            and act[u]['native_revision']
            and act[u]['native_revision'] != str(firstseen[u])]
    check('unit first-seen == ledger native_revision', len(mism), 0)
    norev_cov = [u for u in firstseen if u in act
                 and act[u]['native_revision'] == '']
    check('no-revision units covered are batch-29 re-commits',
          sorted(firstseen[u] for u in norev_cov), [29] * len(norev_cov))
    check('history worker union coverage', len(firstseen), 287)

    # ---------- still-absent families (honest notes) ----------
    skip('48 ACT historical counters + provenance series digest',
         'sources are C:\\Users\\...COMMIT.json rows without native_revision; '
         'archives cover revisions 55-62 only')
    skip('SMOL_RUN provenance rows (6)',
         'SmolVLA run root not vendored; archives are ACT formal runs')
    skip('pi0 CHECKPOINT_INDEX.json', 'not present in vendored set')
    skip('table_loading.tex retained-model timings',
         'MODEL_LOAD_EVENTS carry kind/counts only, no ms; encoder-reuse '
         'loading profiles unvendored')
    skip('dev_fresh / shared_cut / diffusion internals',
         'encoder_reuse development internals unvendored')
    skip('ROOT_COLLECTION.json', 'collection path is a Windows locator')
    skip('FORMAL_TERMINAL.tar contents',
         'digest verified vs raw_files; member-level audit out of scope')
    skip('BOOTSTRAP.log / EVENTS.jsonl line-level audit',
         'digests verified vs raw_files; content audit out of scope')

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
