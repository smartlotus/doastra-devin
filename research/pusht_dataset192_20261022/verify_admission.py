"""Metadata counterexamples only; fixtures are never emitted as real datasets."""
from pathlib import Path
from hashlib import sha256
import copy,json
from .admission import selection

ROOT=Path(__file__).resolve().parents[2]


def run():
    history=json.loads((ROOT/'plans/pusht_data_extension_20261022/HISTORY_160.json').read_text())['rows']
    collection=json.loads((ROOT/'plans/pusht_data_extension_20261022/EXECUTION_CONTRACT.json').read_text())
    audits=json.loads((ROOT/'reports/pusht_pool_a160_20261021_v1/attempt002/OLD_RAW_ADMISSION.json').read_text())['audits']
    rows=copy.deepcopy(history);commits={}
    for unit in collection['collection_units']:
        row=dict(unit,status='QUALIFIED',source_contract=collection['contract_id'],label_qualified=True)
        audit=dict(status='QUALIFIED_RAW_ADMISSION_PASS',root=unit['root'],source_contract=collection['contract_id'],
            original_status='QUALIFIED',label_qualified=True,raw_hashes_verified=True,native_fields=22,
            initial_fingerprint=sha256(('FIXTURE_ONLY_'+str(unit['root'])).encode()).hexdigest())
        rows.append(row);audits[str(unit['root'])]=audit
        commits[str(unit['root'])]=dict(contract_id=collection['contract_id'],unit=unit,row=row,raw_audit=audit,
              raw_provider=dict(tier='PROVIDER_API_FULL_BYTE_SHA256_READBACK',bytes=1,sha256='a'*64))
    terminal=dict(contract_id=collection['contract_id'],status='CLOSED_NEW32_DISPOSITIONS',error_type=None,
        all32_attempted_and_audited=True,opened_new=32,committed_new=32,pending=[],registered=192,units=rows)
    c=dict(terminal_result=terminal,collection_contract_id=collection['contract_id'],historical_units=history,
        collection_units=collection['collection_units'],new_commits=commits,holdout_roots=list(range(2036103200,2036103248)))
    chosen=selection(rows,audits,c)
    if len(chosen['large_roots'])!=96 or len(chosen['small_roots'])!=24 or 2036205001 not in chosen['large_roots']:
        raise ValueError('Registered first48 fixture differs')
    cases=[]
    for case in ('partial_enough48','forged_complete_missing_commits','wrong_audit','duplicate_initial','changed_history'):
        candidate=copy.deepcopy(c);records=copy.deepcopy(rows);raw=copy.deepcopy(audits)
        candidate['terminal_result']['units']=records
        if case=='partial_enough48':candidate['terminal_result'].update(all32_attempted_and_audited=False,opened_new=2,committed_new=2)
        elif case=='forged_complete_missing_commits':candidate['new_commits']={k:v for k,v in candidate['new_commits'].items() if k in ('2036205000','2036205001')}
        elif case=='wrong_audit':raw[str(history[0]['root'])]['raw_hashes_verified']=False
        elif case=='duplicate_initial':
            raw['2036205001']['initial_fingerprint']=raw[str(chosen['large_roots'][0])]['initial_fingerprint']
            candidate['new_commits']['2036205001']['raw_audit']=raw['2036205001']
        else:records[0]['status']='NOT_RUN'
        try:selection(records,raw,candidate)
        except ValueError:cases.append(case)
        else:raise ValueError('Invalid cohort admitted: '+case)
    report=ROOT/'reports/pusht_dataset192_20261022';report.mkdir(exist_ok=True)
    result=dict(status='PASS_192_ADMISSION_METADATA_FIXTURES',positive_first48_nested_selection=True,
        refused_cases=cases,actual_new_data_admission=False,array_export_run=False,model_or_native_calls=0,
        scope='Real historical metadata plus clearly synthetic new-unit metadata; not a completed cohort')
    (report/'LOCAL_ADMISSION_VERIFICATION.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result))


if __name__=='__main__':run()
