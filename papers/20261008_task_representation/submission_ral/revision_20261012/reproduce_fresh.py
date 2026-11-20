"""Standalone fresh-reset source-data calculation; no repository/model access."""
from pathlib import Path
import json
from reproduce_statistics import contrast


def main():
    folder=Path(__file__).resolve().parent
    data=json.loads((folder/'development_fresh.json').read_text())
    groups={}; coverage={}
    for r in data['outcomes']:
        g=groups.setdefault(r['model'],{})
        if r['reset_seed'] in g: raise ValueError('duplicate fresh outcome')
        g[r['reset_seed']]=int(r['success'])
    expected={f'{a}_{s}' for s in (6101,6102) for a in ('base','softself','hardself')}
    if set(groups)!=expected or any(len(v)!=20 for v in groups.values()): raise ValueError('fresh membership')
    effects={f'{a}_{s}_minus_base':contrast(groups[f'base_{s}'],groups[f'{a}_{s}'])
             for s in (6101,6102) for a in ('softself','hardself')}
    for arm in ('softself','hardself'):
        rr=[r for r in data['coverage'] if r['arm']==arm]
        failed=[r for r in rr if not r['base_success']]
        if len(rr)!=40: raise ValueError('coverage membership')
        coverage[arm]={'base_failed_pairs':len(failed),'failed_pairs_with_no_intervention':sum(r['active_calls']==0 for r in failed),
                       'failed_pairs_with_intervention':sum(r['active_calls']>0 for r in failed),
                       'rescued_failures':sum(not r['base_success'] and r['candidate_success'] for r in rr),
                       'lost_successes':sum(r['base_success'] and not r['candidate_success'] for r in rr),
                       'all_pairs_with_no_intervention':sum(r['active_calls']==0 for r in rr)}
    result={'summary':{k:{'successes':sum(v.values()),'n':len(v)} for k,v in groups.items()},
            'contrasts':effects,'coverage':coverage,
            'scope':'120 prospective reset outcomes conditional on two retained heads; separate from original and known-state studies; [0,0] empirical interval is not equivalence'}
    (folder/'reproduced_fresh.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print('Fresh source data reproduced:120 outcomes,four paired contrasts,coverage; denominators separate.')
    return result


if __name__=='__main__': main()
