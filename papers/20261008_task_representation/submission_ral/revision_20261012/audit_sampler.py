"""Independent saved-evidence audit of the supplementary DDIM25 comparison.

Does not import or modify the worker. Partial snapshots are explicitly not results.
"""
from pathlib import Path
import argparse
import hashlib
import json
import math
import zipfile
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[3]
RUN=ROOT/'runs/paper_sampler_20261012'
PLAN=ROOT/'plans/20261012_paper_sampler'


def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))


def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def require(x,message):
    if not x:raise ValueError(message)


def unit(folder,key):
    stem=hashlib.sha256(key.encode()).hexdigest()
    receipt=folder/(stem+'.json');p=receipt.with_suffix('.npz');r=read(receipt)
    require(r['key']==key and sha(p)==r['arrays_sha256'],'committed unit checksum/key drift')
    with np.load(p,allow_pickle=False) as a:arrays={k:a[k] for k in a.files}
    return r['row'],arrays,receipt,p


def physical_hash(a):
    h=hashlib.sha256()
    for name in sorted(a):
        v=a[name];h.update(name.encode());h.update(str(v.dtype).encode());h.update(repr(v.shape).encode());h.update(np.ascontiguousarray(v).tobytes())
    return h.hexdigest()


def audit(partial=False):
    cfg=read(PLAN/'CONTRACT.json')
    canonical=json.dumps({k:v for k,v in cfg.items() if k!='digest'},sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False)
    require(hashlib.sha256(canonical.encode()).hexdigest()==cfg['digest'],'original scientific digest changed')
    require(cfg['episodes']==100 and cfg['max_steps']==1000 and cfg['raw_slice']==[1,7] and
            cfg['success_dxy_m']==.015 and cfg['success_yaw_deg']==5.,'scientific endpoint semantics changed')
    for p,h in cfg['inputs'].items():require(sha(p)==h,'frozen input drift:'+p)
    accepted=cfg['sources'];revisions=[]
    for p in sorted((RUN/'sampler_runtime_revisions').glob('*.json')):
        r=read(p)
        require(r['old_sources']==accepted and r['original_sources']==cfg['sources'] and r['contract_digest']==cfg['digest'],'repair lineage mismatch')
        require(not r['budget_changed'] and not r['scientific_contract_changed'] and bool(r['user_authorization']),'invalid repair scope')
        require(sha(r['verification_file'])==r['verification_sha256'] and read(r['verification_file'])['status']=='PASS','repair qualification drift')
        accepted=r['new_sources'];revisions.append({'file':p.relative_to(ROOT).as_posix(),'sha256':sha(p)})
    state=read(RUN/'PIPELINE_STATE.json')
    archived_sources=[]
    for p,h in accepted.items():
        if sha(ROOT/p)==h:continue
        require(state['status']=='COMPLETE','active accepted source drift:'+p)
        found=False
        for folder in (ROOT/'reports/paper_sampler_20261012/repair_001',ROOT/'reports/paper_sampler_20261012'):
            manifest=read(folder/'SOURCE_SNAPSHOT.json');archive=folder/'SOURCE_SNAPSHOT.zip'
            require(sha(archive)==manifest['archive_sha256'],'frozen source archive checksum drift')
            with zipfile.ZipFile(archive) as z:
                key=Path(p).as_posix()
                if key in z.namelist() and hashlib.sha256(z.read(key)).hexdigest()==h:
                    found=True;archived_sources.append(p);break
        require(found,'completed source has no qualified frozen archive:'+p)
    if not partial:require(state['status']=='COMPLETE','supplement is not complete')
    expected={r['seed']:r for r in cfg['resets']}
    records=[];source_hashes={};used_attempts=set();rows_by_seed={}
    query_files=list((RUN/'units/teacher_queries').glob('*.json'))
    query_by_attempt={}
    for p in query_files:
        q=read(p);attempt=int(q['key'].rsplit('attempt',1)[1])
        require(attempt not in query_by_attempt,'duplicate query attempt')
        query_by_attempt[attempt]=(p,q)
    for p in sorted((RUN/'units/evaluation').glob('*.json')):
        receipt=read(p);row,a,receipt_path,npz=unit(p.parent,receipt['key'])
        seed=row['reset_seed'];steps=row['steps'];n=row['generations']
        require(seed in expected and seed not in rows_by_seed and row['valid'],'invalid/duplicate reset result')
        require(row['contract_digest']==cfg['digest'] and row['initial_state_sha256']==expected[seed]['initial_state_sha256'],'episode contract/initial admission differs')
        require(a['action_xy'].shape==(steps,2) and all(np.isfinite(v).all() for v in a.values()),'action length/nonfinite trace')
        d=np.linalg.norm(a['block_xy']-a['target_xy'],axis=1);y=a['yaw_error_deg']
        require(len(d)==steps+1 and np.allclose(d,a['dxy'],rtol=0,atol=1e-12),'saved physical distance mismatch')
        require(np.allclose(abs(a['signed_yaw_error_deg']),y,rtol=0,atol=1e-12),'signed yaw mismatch')
        hits=np.flatnonzero((d<=.015)&(y<=5.));success=bool(len(hits))
        require(success==row['success'] and not row['initial_success'],'success predicate differs')
        require((success and hits[0]==steps==row['first_success_step']) or (not success and steps==1000),'first attainment/incomplete episode differs')
        require(np.array_equal(a['replan_steps'],np.arange(0,steps,6)) and n==len(a['replan_steps'])==row['teacher_online_queries'],'H6 cadence/count mismatch')
        initial_path=RUN/'initial_states'/f'{seed}.npz'
        with np.load(initial_path,allow_pickle=False) as initial:
            require(physical_hash({k:initial[k] for k in initial.files})==expected[seed]['initial_state_sha256'],'full initial physical hash mismatch')
        source_hashes[initial_path.relative_to(ROOT).as_posix()]=sha(initial_path)
        slices=[]
        require(len(row['query_receipts'])==n,'query receipt count differs')
        for index,qref in enumerate(row['query_receipts']):
            attempt=qref['attempt'];require(attempt in query_by_attempt and attempt not in used_attempts,'missing/reused scientific query')
            path,qr=query_by_attempt[attempt]
            qrow,raw,qp,qa=unit(path.parent,qr['key'])
            require(qrow['episode_key']==receipt['key'] and qrow['query_index']==qref['query_index']==index and qrow['NFE']==25 and qrow['raw_slice']==[1,7],'query policy/slice provenance differs')
            require(qref['absolute_step']==index*6 and raw['raw16'].shape==(16,2),'raw chunk alignment differs')
            served=raw['raw16'][1:7].astype(np.float32)
            require(hashlib.sha256(np.ascontiguousarray(served).tobytes()).hexdigest()==qref['served_sha256'],'served chunk checksum differs')
            for camera in ('cam_top','cam_side'):
                pixels=raw[camera]
                require(pixels.shape==(2,224,224,3) and pixels.dtype==np.uint8 and min(float(f.std()) for f in pixels)>=2.,'genuine input shape/pixel health differs')
            slices.append(served);used_attempts.add(attempt)
            source_hashes[qp.relative_to(ROOT).as_posix()]=sha(qp);source_hashes[qa.relative_to(ROOT).as_posix()]=sha(qa)
        require(np.array_equal(np.concatenate(slices)[:steps],a['action_xy']),'executed controls differ from actual raw teacher lanes')
        rows_by_seed[seed]=row
        source_hashes[receipt_path.relative_to(ROOT).as_posix()]=sha(receipt_path);source_hashes[npz.relative_to(ROOT).as_posix()]=sha(npz)
        records.append({'reset_seed':seed,'success':success,'steps':steps,'calls':n,
                        'final_mm':float(d[-1]*1000),'final_yaw_deg':float(y[-1]),'trace_sha256':receipt['arrays_sha256']})
    if not partial:require(set(rows_by_seed)==set(expected),'complete retained100-state matrix required')
    ledger=read(RUN/'teacher_query_ledger.json')
    require(ledger['attempted']<=17011 and ledger['evaluation']<=16900,'registered attempt ceiling exceeded')
    cost=None
    if not partial:
        cost=read(RUN/'COST_RESULT.json')
        require(cost['status']=='COMPLETE' and cost['protocol']==cfg['cost'] and len(cost['warm_raw_ms'])==100,'fixed cost probe differs')
        require(np.isfinite(cost['warm_raw_ms']).all() and np.isclose(np.median(cost['warm_raw_ms']),cost['warm_ms_p50']) and
                np.isclose(np.percentile(cost['warm_raw_ms'],95),cost['warm_ms_p95']),'latency quantile mismatch')
        require(cost['parameters_total']==266551074 and cost['torch']=='2.10.0+cu128','teacher architecture/software differs')
        require(ledger['cost']>=111 and ledger['attempted']==ledger['evaluation']+ledger['cost'],'all scientific calls not accounted')
        require(ledger['attempted']-len(used_attempts)-111<=200,'actual recomputation allowance exceeded')
        source_hashes[(RUN/'COST_RESULT.json').relative_to(ROOT).as_posix()]=sha(RUN/'COST_RESULT.json')
    report={'status':'VALID_PARTIAL_NOT_A_SCIENTIFIC_RESULT' if partial else 'PASS','contract_digest':cfg['digest'],
            'complete_episodes':len(records),'successes':sum(r['success'] for r in records),'rows':records,
            'executed_controls':sum(r['steps'] for r in records),'used_actual_queries':len(used_attempts),
            'cost':cost,'ledger_snapshot':ledger,'operational_revisions':revisions,'source_hashes':source_hashes,
            'completed_source_files_verified_from_archive':archived_sources,
            'scope':'retained P1 pool; saved-action/physical/full-initial/input provenance, not new independent confirmation',
            'uncommitted_or_recomputed_query_attempts':sorted(set(query_by_attempt)-used_attempts)}
    output=HERE/('SAMPLER_AUDIT_PARTIAL.json' if partial else 'SAMPLER_AUDIT.json')
    output.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print(f'Sampler saved-evidence audit {report["status"]}: {len(records)}/100 episodes; {len(used_attempts)} used raw queries.')
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--partial',action='store_true')
    audit(parser.parse_args().partial)
