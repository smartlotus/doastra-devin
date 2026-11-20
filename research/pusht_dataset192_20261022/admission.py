"""Require the complete fixed extension before selecting any training episode."""
from research.pusht_pool_a160_20261021_v1.common import require

AUDIT_STATUS={
    'QUALIFIED':'QUALIFIED_RAW_ADMISSION_PASS',
    'LABEL_FAIL':'LABEL_FAIL_RAW_OUTCOME_CONFIRMED_NOT_TRAINABLE',
    'RESOURCE_CENSORED':'RESOURCE_CENSORED_PREFIX_AUDITED_NOT_TRAINABLE',
}


def selection(records,audits,c):
    terminal=c['terminal_result'];cid=c['collection_contract_id']
    require(terminal['contract_id']==cid and terminal['status']=='CLOSED_NEW32_DISPOSITIONS'
            and terminal['error_type'] is None and terminal['all32_attempted_and_audited'] is True
            and terminal['opened_new']==terminal['committed_new']==32 and not terminal['pending'],
            'Complete audited32 required; running/paused/UNKNOWN prefixes cannot admit data')
    require(terminal['units']==records and terminal['registered']==192,'Terminal/records binding differs')
    require(len(records)==192 and len({r['root'] for r in records})==192
            and [r['ordinal'] for r in records]==list(range(192)),'Full192 registered order required')
    require(records[:160]==c['historical_units'],'Historical160 was changed')
    require(len(c['collection_units'])==32,'Fixed extension size differs')
    commits=c['new_commits']
    require(set(commits)=={str(u['root']) for u in c['collection_units']},'Missing/extra new commit')
    for row,unit in zip(records[160:],c['collection_units']):
        require(all(row[k]==unit[k] for k in ('root','ordinal','condition','delta','key')),'New unit identity/order differs')
        require(row['source_contract']==cid and row['status'] in AUDIT_STATUS,'Unknown/new source cannot be selected')
        commit=commits[str(row['root'])]
        require(commit['contract_id']==cid and commit['unit']==unit and commit['row']==row
                and commit['raw_audit']==audits[str(row['root'])],'Commit/raw audit differs')
        provider=commit['raw_provider']
        require(provider['tier']=='PROVIDER_API_FULL_BYTE_SHA256_READBACK' and provider['bytes']>0
                and len(provider['sha256'])==64,'New raw provider confirmation missing')
    expected={str(row['root']) for row in records if row['status'] in AUDIT_STATUS}
    require(set(audits)==expected and len(expected)==144,'All112old+32new state-specific audits required')
    for row in records:
        if row['status'] not in AUDIT_STATUS:continue
        a=audits[str(row['root'])]
        require(a['status']==AUDIT_STATUS[row['status']] and a['root']==row['root']
                and a['source_contract']==row['source_contract'] and a['original_status']==row['status']
                and a['native_fields']==22 and a['raw_hashes_verified'] is True
                and a['label_qualified']==(row['status']=='QUALIFIED'),'Wrong or incomplete raw admission')
    picked={condition:[r for r in records if r['condition']==condition and r['status']=='QUALIFIED'][:48]
            for condition in ('home','target_x_p030')}
    if any(len(rows)!=48 for rows in picked.values()):return None
    large=[r['root'] for rows in picked.values() for r in rows]
    small=[r['root'] for rows in picked.values() for r in rows[:12]]
    require(len({audits[str(root)]['initial_fingerprint'] for root in large})==96,'Duplicate selected physical state')
    excluded=set(c['holdout_roots'])|set(c.get('excluded_roots',[2036102999]))
    require(not set(large)&excluded,'Holdout/qualification leakage')
    return dict(large_roots=large,small_roots=small,fit_roots=small,
        rule='First48audited_per_condition_in_registered192_order',
        retrospective_stratum_disclosed=True,complete_new32_verified=True)
