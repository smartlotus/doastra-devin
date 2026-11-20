from pathlib import Path
import hashlib
import json
import os
import shutil
import time


def require(value, message):
    if not value:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def sha(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024**2), b''):
            result.update(block)
    return result.hexdigest()


def write(path, value, replace=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = (json.dumps(value, indent=2, allow_nan=False) + '\n').encode()
    temporary = path.with_name('.' + path.name + '.tmp') if replace else path
    with temporary.open('wb' if replace else 'xb') as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())
    if replace:
        os.replace(temporary, path)


def copy_verified(source, target, expected):
    source, target = Path(source), Path(target)
    require(source.is_file() and source.stat().st_size == expected['bytes'], 'Source size/missing')
    require(not target.exists(), 'Do not overwrite an earlier cache')
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, target)
    require(target.stat().st_size == expected['bytes'] and sha(target) == expected['sha256'],
            'Copied raw content hash differs')
    return target


def validate_registry(records, c):
    expected = c['historical_units']+c['collection_units']
    require(len(records) == len(expected) == 160, 'Full160 registered denominator')
    for actual, unit in zip(records, expected):
        require(all(actual.get(k) == unit[k] for k in ('root', 'ordinal', 'condition', 'delta', 'key')),
                'Root/order/condition/delta/key differs from frozen160 registry')
        historical = unit['ordinal'] < 128
        require(actual.get('stratum') == ('historical' if historical else 'prospective'), 'Missing stratum identity')
        source = c['parent_contract_id'] if historical else c['contract_id']
        require(actual.get('source_contract', source) == source, 'Wrong parent/new source contract')
        if actual.get('status') in {'QUALIFIED', 'LABEL_FAIL', 'RESOURCE_CENSORED'}:
            require(actual.get('source_contract') == source, 'Known result lacks actual source binding')


def validate_old(records, old, c, audits):
    require(len(records) == 128 and len(old['units']) == 128, 'Old128 denominator')
    committed = [u for u in old['units'] if u['disposition'] == 'COMMITTED_RAW_NOT_INDEPENDENTLY_AUDITED']
    require(len(committed) == 112 and set(audits) == {str(u['root']) for u in committed}, 'All112 audit identities required')
    outcomes = {}
    expected_pass = dict(QUALIFIED='QUALIFIED_RAW_ADMISSION_PASS',
        LABEL_FAIL='LABEL_FAIL_RAW_OUTCOME_CONFIRMED_NOT_TRAINABLE',
        RESOURCE_CENSORED='RESOURCE_CENSORED_PREFIX_AUDITED_NOT_TRAINABLE')
    for actual, saved, unit in zip(records, old['units'], c['historical_units']):
        require(all(actual.get(k) == unit[k] for k in ('root', 'ordinal', 'condition', 'delta', 'key')),
                'Historical frozen identity differs')
        status = saved.get('producer_status') if saved['disposition'] == 'COMMITTED_RAW_NOT_INDEPENDENTLY_AUDITED' else (
            'UNKNOWN' if saved['disposition'] == 'OPENED_WITHOUT_DURABLE_COMMIT' else 'NOT_RUN')
        require(actual['status'] == status and actual['source_contract'] == c['parent_contract_id'] and
                actual['stratum'] == 'historical', 'Historical disposition/source changed')
        outcomes[status] = outcomes.get(status, 0)+1
        if str(unit['root']) in audits:
            a = audits[str(unit['root'])]
            require(a.get('status') == expected_pass[status] and a.get('raw_hashes_verified') is True and
                    a.get('native_fields') == 22 and a['root'] == unit['root'] and
                    a['source_contract'] == c['parent_contract_id'] and a['original_status'] == status and
                    a['label_qualified'] == (status == 'QUALIFIED'), 'Incomplete/wrong-state old raw admission')
    require(outcomes == dict(QUALIFIED=99, LABEL_FAIL=8, RESOURCE_CENSORED=5, UNKNOWN=1, NOT_RUN=15),
            'Preserve112/1/15 and99/8/5 historical outcomes')


def selection(records, audits, c):
    """Retain registered ordering, require audit admission and unique identities."""
    require(len(records) == 160 and len({r['root'] for r in records}) == 160, 'Full160 denominator')
    require([r['ordinal'] for r in records] == list(range(160)), 'Registered ordering differs')
    validate_registry(records, c)
    picked = {}
    for condition in ('home', 'target_x_p030'):
        eligible = []
        for row in records:
            if row['condition'] != condition or row.get('status') != 'QUALIFIED':
                continue
            audit = audits.get(str(row['root']))
            require(audit is not None and audit['label_qualified'] and
                    audit['original_status'] == 'QUALIFIED' and audit['raw_hashes_verified'] and
                    audit['source_contract'] == row['source_contract'], 'Unaudited qualified row')
            eligible.append(row)
        if len(eligible) < 48:
            return None
        picked[condition] = eligible[:48]
    large = [r['root'] for rows in picked.values() for r in rows]
    small = [r['root'] for rows in picked.values() for r in rows[:12]]
    identities = [audits[str(root)]['initial_fingerprint'] for root in large]
    require(len(set(identities)) == 96, 'Repeated selected physical initial state')
    return dict(large_roots=large, small_roots=small, fit_roots=small,
                rule='First48audited_per_condition_in_explicit_old128_then_new32_order',
                retrospective_stratum_disclosed=True)


def guard(deadline, directory, floor=8*1024**3):
    require(time.time() < deadline, 'Frozen lease/stage wall cap')
    require(shutil.disk_usage(directory).free >= floor, 'Frozen disk floor')
