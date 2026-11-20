"""Hand-computed synthetic arithmetic fixtures; no policy/environment involved."""
import argparse
import copy
import json
from pathlib import Path
from .analysis import summarize,ENDPOINTS,CONDITIONS
from research.pi0_min_train_20261021.core import sha,write


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);a=p.parse_args()
    roots=list(range(6));rows=[]
    for endpoint in ENDPOINTS:
        for root in roots:
            for condition in CONDITIONS:
                success=(endpoint==ENDPOINTS[1] and root==0)
                rows.append(dict(endpoint=endpoint,root=root,condition=condition,
                   status='VALID_SUCCESS' if success else 'VALID_FAILURE',success=success,
                   proposals=[dict(step=0,query_step=0,lane=0,action=[.2,0.],legal=True)]))
    full=summarize(rows,roots)
    assert full['paired_success_difference']==1/6 and full['paired_success_difference_bounds']==[1/6,1/6]
    assert full['development_signal'] and full['registered_root_clusters']==6
    assert full['root_effects']==[1.,0.,0.,0.,0.,0.]
    missing=summarize([r for r in rows if r is not rows[-1]],roots)
    assert missing['paired_success_difference'] is None and not missing['development_signal']
    assert missing['paired_success_difference_bounds']==[2/12,3/12]
    invalid=copy.deepcopy(rows);invalid[0].update(status='INVALID',success=False,proposals=[])
    result=summarize(invalid,roots)
    assert result['paired_success_difference'] is None and result['paired_success_difference_bounds']==[1/12,2/12]
    assert result['endpoints'][ENDPOINTS[0]]['registered']==12
    zeros=copy.deepcopy(rows)
    for row in zeros:row['proposals']=[]
    assert not summarize(zeros,roots)['development_signal']
    refuse=copy.deepcopy(rows);refuse[0]['proposals'][0]['legal']=False
    result=summarize(refuse,roots);assert not result['development_signal']
    assert result['endpoints'][ENDPOINTS[0]]['first_envelope_refusal']['reason']=='ENVELOPE_REFUSAL'
    try:summarize(rows+[rows[0]],roots)
    except ValueError:pass
    else:raise AssertionError('Duplicate inflates denominator')
    value=dict(status='SYNTHETIC_PAIRED_ANALYSIS_PASS',checks=['known2of12 net improvement','six cluster bootstrap',
       'missing and INVALID preserve24 and produce bounds only','zero proposal compliance undefined prevents signal',
       'envelope refusal reported and prevents95percent gate','duplicate refused'],
       source_sha256=sha(Path(__file__).with_name('analysis.py')),actual_scientific_episodes=0,actual_model_calls=0)
    write(a.output,value);print(json.dumps(value))

if __name__=='__main__':main()
