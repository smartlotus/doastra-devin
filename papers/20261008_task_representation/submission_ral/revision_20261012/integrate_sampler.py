"""Derive publication tables/statistics for the audited DDIM25 supplement."""
from pathlib import Path
import json
import math
import numpy as np
from audit_evidence import wilson,paired,write

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[3]


def integrate():
    a=json.loads((HERE/'EVIDENCE_AUDIT.json').read_text())
    s=json.loads((HERE/'SAMPLER_AUDIT.json').read_text())
    if s['status']!='PASS' or s['complete_episodes']!=100:raise ValueError('full raw sampler audit required')
    original=json.loads((ROOT/'runs/p1_closeout_20261008/ANALYSIS.json').read_text())
    rows={r['reset_seed']:r for r in s['rows']}
    contrasts={}
    for name in ('teacher','fte_6101','fte_6102'):
        contrasts[name]=paired({r['reset_seed']:r for r in original['rows'][name]},rows)
    # Additional follow-up contrasts are separate from the original four BC tests.
    previous=0
    for i,name in enumerate(sorted(contrasts,key=lambda k:contrasts[k]['mcnemar_p'])):
        previous=max(previous,min(1.,(3-i)*contrasts[name]['mcnemar_p']))
        contrasts[name]['holm_three_followup_p']=previous
    c=s['cost'];k=s['successes']
    lo,hi=wilson(k,100)
    ratios={name:{'generation_ratio':c['warm_ms_p50']/a['costs'][name]['warm_ms_p50'],
                  'capability_gap_pp':k-a['models'][name]['successes']} for name in ('fte_6101','fte_6102')}
    report={'status':'AUDITED_SUPPLEMENT_INTEGRATED','successes':k,'n':100,'wilson_95':[lo,hi],
        'cost':c,'contrasts':contrasts,'fte_comparisons':ratios,'rows':s['rows'],
        'scientific_attempts':s['ledger_snapshot'],'complete_successful_episode_queries':s['used_actual_queries'],
        'scope':'later serving-recipe comparison on retained P1 pool; exploratory contrasts, no new independent confirmation',
        'sampling_limit':'same episode seed procedure, different scheduler consumes different subsequent random draws; no isolated NFE causal claim',
        'equivalence_claim':False,'whole_robot_frequency_claim':False}
    write(HERE/'SAMPLER_PUBLICATION.json',report)
    row=f"DDIM25 & {k}/100 & {lo*100:.1f}--{hi*100:.1f} & {c['parameters_total']/1e6:.2f} & {c['warm_ms_p50']:.0f}/{c['warm_ms_p95']:.0f} " + r'\\'
    (HERE/'table_sampler_result.tex').write_text(row+'\n',encoding='utf-8')
    row=f"DDIM25 & {c['model_load_ms']:,.2f} & {c['cold_first_call_ms']:,.2f} & {c['cuda_peak_allocated_bytes']/2**20:,.1f} " + r'\\'
    (HERE/'table_sampler_loading.tex').write_text(row+'\n',encoding='utf-8')
    lines=[]
    for name,label in [('teacher','DDPM100'),('fte_6101','FTE 6101'),('fte_6102','FTE 6102')]:
        v=contrasts[name];lower,upper=v['paired_bootstrap_95_pp']
        lines.append(f"{label} & {v['difference_pp']:+.0f} & {lower:.0f}--{upper:.0f} & {v['wins']}/{v['losses']} & {v['holm_three_followup_p']:.2g} "+r'\\')
    (HERE/'table_sampler_paired.tex').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('Audited DDIM25 supplement integrated; no equivalence/independent-confirmation claim.')
    return report


if __name__=='__main__':integrate()
