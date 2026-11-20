"""Inspect selected evidence while the complete provider tar SHA is streamed."""
from collections import Counter
import io
import json
import tarfile
from pathlib import PurePosixPath
import numpy as np
from .evaluation import units
from .legal import METRIC
from .prefix import PREFIX_CAPS,MODEL_CAPS


class EvidenceSink:
    def __init__(self,limit):
        if type(limit) is not int or limit<=0:raise ValueError('Explicit host evidence memory budget required')
        self.limit=limit;self.total=0;self.files={};self.buffer=bytearray();self.member=None;self.left=0;self.padding=0;self.keep=False
    def write(self,block):
        self.buffer.extend(block)
        while True:
            if self.left:
                n=min(self.left,len(self.buffer))
                if not n:break
                if self.keep:
                    self.files[self.member.name].extend(self.buffer[:n]);self.total+=n
                    if self.total>self.limit:raise ValueError('Host evidence memory budget exhausted')
                del self.buffer[:n];self.left-=n
                if self.left:break
            if self.padding:
                n=min(self.padding,len(self.buffer));del self.buffer[:n];self.padding-=n
                if self.padding:break
            if len(self.buffer)<512:break
            raw=bytes(self.buffer[:512]);del self.buffer[:512]
            if not raw.strip(b'\0'):continue
            m=tarfile.TarInfo.frombuf(raw,'utf-8','strict');self.member=m;self.left=m.size;self.padding=(-m.size)%512
            path=PurePosixPath(m.name)
            if path.is_absolute() or '..' in path.parts:raise ValueError('Unsafe archive evidence path')
            self.keep=m.isfile() and (m.name.startswith('run/') or m.name.startswith('input_transport/')) and (m.name.endswith(('.json','.jsonl')) or (m.name.startswith('run/evaluation/') and m.name.endswith('.npz')))
            if self.keep:
                if m.name in self.files:raise ValueError('Duplicate archive evidence')
                self.files[m.name]=bytearray()
        return len(block)
    def finish(self):
        if self.left or self.padding:raise ValueError('Truncated archive member')
        return self.files


def accept(files,contract,outer,*,expected_data_provider=None):
    def read(name):
        if 'run/'+name not in files:raise ValueError('Required archived evidence missing: '+name)
        return json.loads(files['run/'+name])
    job=read('RESULT.json');evaluation=read('evaluation/FINAL.json');prefix=read('prefix/RESULT.json')
    if contract.get('data_materialization')=='CLOUD_VERIFIED_INPUTS':
        if expected_data_provider is None:raise ValueError('Frozen expected data provider required for cloud input audit')
        from .data_transport import verified_proof
        receipt=json.loads(files['input_transport/RESTORE_RECEIPT.json'])
        verified_proof(expected_data_provider,receipt)
        raw=bytes(files['input_transport/provider_descriptor.json'])
        import hashlib
        ref=expected_data_provider['descriptor']
        if len(raw)!=ref['bytes'] or hashlib.sha256(raw).hexdigest()!=ref['sha256']:
            raise ValueError('Archived actual input descriptor differs')
        descriptor=json.loads(raw)
        if any(descriptor[k]!=expected_data_provider[k] for k in ('artifact','parts')):
            raise ValueError('Archived input descriptor does not bind the original data')
    if job!= {k:v for k,v in outer['result'].items() if k not in ('actual_optimizer_updates','confirmed_optimizer_updates','actual_call_counts','truncated_call_tail')}:
        raise ValueError('Outer result differs from provider archive RESULT')
    if job['result']!=evaluation or evaluation['status'] not in ('DEVELOPMENT_SIGNAL','VALID_NEGATIVE'):
        raise ValueError('Evaluation summary differs')
    if prefix['status']!='MX_SAME_RUNTIME_PREFIX_PASS' or prefix.get('model_calls')!=MODEL_CAPS or any(prefix['native_charged'].get(k)!=v for k,v in PREFIX_CAPS.items()):
        raise ValueError('Actual same-runtime prefix incomplete')
    counts=Counter()
    for name,raw in files.items():
        if name.startswith('run/training/') and '/CALLS_' in name and name.endswith('.jsonl'):
            for row in raw.decode().splitlines():counts[json.loads(row)['event']]+=1
    expected=dict(current_forward=500,anchor_forward=500,backward=500,optimizer_returned=500,zero_latent_verified=1000)
    if dict(counts)!=expected or outer['result']['actual_call_counts']!=expected:raise ValueError('Actual full call journals differ from declared500')
    summaries={a:read(f'training/{a}/FINAL.json') for a in contract['arms']}
    if summaries['C0']['theta0']!=summaries['C1']['theta0'] or any(v['step']!=250 for v in summaries.values()):
        raise ValueError('Actual trained arm identity/steps differ')
    for step in range(1,251):
        if read(f'training/C0/STEP_{step:04}.json')['inputs']!=read(f'training/C1/STEP_{step:04}.json')['inputs']:
            raise ValueError('Provider archive paired input mismatch')
    rows=[];legal={a:dict(L=0,T=0) for a in contract['arms']}
    successes={a:0 for a in contract['arms']};conditions={a:{k:0 for k in contract['conditions']} for a in contract['arms']}
    initials={}
    for unit in units(contract):
        row=read('evaluation/'+unit['id']+'.RESULT.json')
        if row['unit']!=unit or row['status'] not in ('VALID','VALID_FAILURE'):raise ValueError('Actual evaluation matrix incomplete')
        if type(row.get('success')) is not bool:raise ValueError('Typed episode success required')
        pair=(unit['root'],unit['condition'])
        if not row.get('initial_state_sha256') or (pair in initials and initials[pair]!=row['initial_state_sha256']):raise ValueError('Archived pair reset differs')
        initials[pair]=row['initial_state_sha256']
        if 'run/evaluation/'+unit['id']+'.STORAGE_UNKNOWN.json' in files:raise ValueError('Unresolved evaluation publication')
        raw=bytes(files['run/evaluation/'+row['trajectory_path']])
        import hashlib
        if hashlib.sha256(raw).hexdigest()!=row['trajectory_sha256']:raise ValueError('Archived trajectory SHA differs')
        with np.load(io.BytesIO(raw),allow_pickle=False) as z:
            chunks=z['physical_candidates'];mask=z['legal_mask'];actions=z['action_xy']
            if chunks.ndim!=3 or chunks.shape[1:]!=(6,2) or mask.shape!=chunks.shape[:2]:raise ValueError('Archived candidate shape differs')
            actual=np.isfinite(chunks).all(2)&(np.abs(chunks)<=1).all(2);L=int(actual.sum());T=int(actual.size);n=len(actions)
            if not np.array_equal(mask,actual) or not np.array_equal(actions,chunks.reshape(-1,2)[:n]):raise ValueError('Archived candidates/actions differ')
            if row['candidate_metric'].get('metric')!=METRIC or any(row['candidate_metric'].get(k)!=v for k,v in dict(L=L,T=T,executed_vectors=n,unexecuted_candidates=T-n).items()):raise ValueError('Archived L/T summary differs')
            if row['status']=='VALID_FAILURE' and (T<6 or L==T or not np.isfinite(chunks).all() or actual[-1].all() or n!=T-6 or not actual[:-1].all()):raise ValueError('False archived refusal')
            if row['status']=='VALID' and (not actual.all() or not 1<=n<=1000 or T-n>=6):raise ValueError('Archived valid episode has extra/rejected candidates')
            dxy=z['dxy'];yaw=z['yaw_error_deg']
            if dxy.shape!=(n+1,) or yaw.shape!=(n+1,) or not np.isfinite(dxy).all() or not np.isfinite(yaw).all():raise ValueError('Archived task-state length/finite differs')
            hit=np.flatnonzero((dxy<=.015)&(yaw<=5))
            if hit.size and int(hit[0])==0:raise ValueError('Initially successful episode is invalid')
            expected_success=bool(hit.size) and row['status']=='VALID'
            if row['success']!=expected_success or (expected_success and int(hit[0])!=n):raise ValueError('Archived task success predicate differs')
        for key in ('L','T'):legal[unit['arm']][key]+=row['candidate_metric'][key]
        successes[unit['arm']]+=row['success'];conditions[unit['arm']][unit['condition']]+=row['success']
        rows.append(row)
    if evaluation['rows']!=rows or evaluation['valid']!=len(rows) or evaluation['legal']!=legal:
        raise ValueError('Actual matrix/denominator differs from final summary')
    signal=successes['C1']-successes['C0']>=2 and all(conditions['C1'][k]>=conditions['C0'][k] for k in contract['conditions']) and all(legal[a]['T']>0 and 100*legal[a]['L']>=95*legal[a]['T'] for a in legal)
    if evaluation['status']!=('DEVELOPMENT_SIGNAL' if signal else 'VALID_NEGATIVE') or evaluation['successes']!=successes or evaluation['condition_successes']!=conditions:
        raise ValueError('Archived development decision differs from actual rows')
    return dict(actual_optimizer_updates=counts['optimizer_returned'],actual_evaluation_episodes=len(rows),actual_call_counts=dict(counts),
                result=evaluation,provider_archive_evidence_verified=True)
