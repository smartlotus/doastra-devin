"""Publication records/tables from the fully audited frozen R3M comparison."""
from pathlib import Path
import json
from audit_evidence import write

HERE=Path(__file__).resolve().parent


def integrate():
    r=json.loads((HERE/'ROBOT_PRIOR_AUDIT.json').read_text())
    if r['status']!='PASS' or r['episodes']!=200:raise ValueError('complete raw R3M audit required')
    result={'status':'AUDITED_ROBOT_PRIOR_INTEGRATED','summary':r['summary'],'contrasts':r['contrasts'],
            'costs':r['costs'],'training':r['training'],'scope':r['scope'],'rows':r['rows'],
            'teacher_queries':0,'training_updates':6000}
    write(HERE/'ROBOT_PRIOR_PUBLICATION.json',result)
    rows=[];loading=[];pairs=[]
    for seed in (6101,6102):
        name=f'r3m_{seed}';s=r['summary'][name];c=r['costs'][name];lo,hi=s['wilson_95']
        rows.append(f"R3M {seed} & {s['successes']}/100 & {lo*100:.1f}--{hi*100:.1f} & {c['parameters_total']/1e6:.2f} & {c['warm_ms_p50']:.2f}/{c['warm_ms_p95']:.2f} "+r'\\')
        loading.append(f"R3M {seed} & {c['model_load_ms']:,.2f} & {c['cold_first_call_ms']:,.2f} & {c['cuda_peak_allocated_bytes']/2**20:,.1f} "+r'\\')
        for reference,label in [(f'fte_{seed}','FTE'),(f'imagenet_frozen_{seed}','Frozen BC')]:
            v=r['contrasts'][name+'_vs_'+reference];lo,hi=v['paired_bootstrap_95_pp']
            pairs.append(f"{seed}, {label} & {v['difference_pp']:+.0f} & $[{lo:.0f},{hi:.0f}]$ & {v['wins']}/{v['losses']} & {v['holm_four_followup_p']:.2g} "+r'\\')
    for name,lines in [('table_robot_result.tex',rows),('table_robot_loading.tex',loading),('table_robot_paired.tex',pairs)]:
        (HERE/name).write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('Complete R3M retained-pool evidence converted to publication tables; no seed selection.')
    return result


if __name__=='__main__':integrate()
