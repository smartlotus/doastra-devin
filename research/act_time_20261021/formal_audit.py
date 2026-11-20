"""Recompute outcomes from saved trajectories; six roots remain the sample units."""
import math
from .formal_contract import ARMS, CONDITIONS, digest, read
from .formal_ledger import Ledger


def audit(folder, contract):
    ledger=Ledger(folder,contract); summary=ledger.summary(); pairs={}
    for unit in summary['rows']:
        if unit['status'] in ('NOT_RUN','UNKNOWN_OPEN_NO_REPLAY'):continue
        d=ledger.directory(unit['id']); receipt=read(d/'COMMIT.json'); row=receipt['row']
        raw=read(d/'TRAJECTORY.json'); states=raw['states']; actions=raw['actions']; n=len(actions)
        if len(states)!=n+1 or n>contract['max_controls'] or row['steps']!=n:
            raise ValueError('Trajectory denominator differs')
        if any(len(a)!=2 or not all(math.isfinite(v) and abs(v)<=1 for v in a) for a in actions):
            raise ValueError('Invalid recorded action')
        hit=[i for i,s in enumerate(states) if s['dxy']<=.015 and s['yaw_error_deg']<=5]
        expected='INVALID_INITIAL' if hit and hit[0]==0 else ('SUCCESS' if hit else 'FAILURE')
        if expected!=unit['status'] or (expected=='SUCCESS' and hit[0]!=n):
            raise ValueError('Original first simultaneous success differs')
        if expected=='INVALID_INITIAL' and n:raise ValueError('Initially successful root executed controls')
        if digest(states[0])!=row['initial_sha256']:raise ValueError('Initial fingerprint differs')
        pair=(unit['root'],unit['condition']); value=pairs.setdefault(pair,{})
        value[unit['arm']]=dict(status=expected,initial_sha256=row['initial_sha256'])
    contrasts={name:[] for name in ['ACT_TE-ACT_H6','ACT_TE-ACT_H1','ACT_H1-ACT_H6']}
    mask=[]
    for root in contract['development_roots']:
        root_values={k:[] for k in contrasts}
        for condition in CONDITIONS:
            p=pairs.get((root,condition),{})
            if len({v['initial_sha256'] for v in p.values()})>1:raise ValueError('Paired initial identity differs')
            valid=len(p)==3 and all(v['status']!='INVALID_INITIAL' for v in p.values())
            mask.append(dict(root=root,condition=condition,common_valid_pair=valid))
            if valid:
                for key in contrasts:
                    a,b=key.split('-');root_values[key].append(int(p[a]['status']=='SUCCESS')-int(p[b]['status']=='SUCCESS'))
        for key,values in root_values.items():
            contrasts[key].append(dict(root=root,paired_conditions=len(values),
                                       delta=sum(values)/len(values) if values else None))
    return dict(summary,common_pairmask=mask,root_cluster_contrasts=contrasts,
                scientific_complete=summary['counts']['NOT_RUN']==0 and summary['counts']['UNKNOWN_OPEN_NO_REPLAY']==0,
                independent_sample_size=6,optimization_updates=0)
