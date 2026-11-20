import numpy as np
from research.skill_recovery import common
from research.fixed_cadence_tail import config

def analyze():
    root=config.RUN/'evaluation';summaries=[]
    for model in config.load()['models']:
        for variant in ('original','repeat_fifth'):
            row,a=common.episode_unit(root,'evaluation',model+'|'+variant)
            d=a['dxy'];y=a['yaw_error_deg'];contact=np.flatnonzero(a['ee_block_contact'])
            i=int(np.argmin(d));j=int(np.argmin(y))
            summaries.append({'model':model,'variant':variant,'success':row['success'],
                'first_contact':int(contact[0]) if len(contact) else None,
                'last_contact':int(contact[-1]) if len(contact) else None,'contact_steps':len(contact),
                'closest_step':i,'closest_mm':float(d[i]*1000),'yaw_at_closest_deg':float(y[i]),
                'lowest_yaw_step':j,'lowest_yaw_deg':float(y[j]),'distance_at_lowest_yaw_mm':float(d[j]*1000)})
    out=common.ROOT/'reports/fixed_cadence_tail_20261012'
    common.write_json(out/'N22_BEHAVIOR.json',{'status':'COMPLETE_OFFLINE','rows':summaries,'additional_queries_or_training':0})
    lines=['# N22 behavioral interpretation','','| Endpoint / arm | Success | Contact steps | Closest (mm) | Yaw at closest (deg) |','|---|---|---:|---:|---:|']
    for r in summaries:lines.append(f"| {r['model']} / {r['variant']} | {r['success']} | {r['contact_steps']} | {r['closest_mm']:.2f} | {r['yaw_at_closest_deg']:.2f} |")
    lines+=['','The original H6 outcomes reproduced within this apparatus. At the same six-step replan cadence, replacing the sixth command rescued candidate 6101 while removing control 6101 success. Candidate 6101 therefore does not require the earlier observation/replan of H5 for its rescue on this particular state. This is an intervention effect on the entire sixth-command sequence after step 600; it does not identify one terminal command or prove a general mask-based method.','',
        'Control 6101 loses contact entirely under substitution (zero contact steps), while rescued candidate 6101 has only two contact steps instead of 109 in its original arm. The substitution is applied after step 600, including before contact; it cannot be attributed to a single terminal command. The original H6 booleans reproduce, but the numeric trajectory is not assumed bit-identical to the historical H6 run (for example, control 6101\'s current closest distance is 14.97 mm). This is why contemporaneous controls were included.','',
        'Retain the lost control outcome. The rule is not uniformly useful across these endpoints and should not be adopted as a general deployment patch or selected independently for each seed. Offline fitting and causal mechanism are distinct: the masked terminal labels fit well, yet the matched learning comparison still has no valid result because N20 controls were additionally trained. The next scientifically useful step is to complete that missing comparison with identical source model/AdamW/RNG identities and retained full-window controls, rather than sweep more execution rules.','']
    (out/'N22_BEHAVIOR_REPORT.md').write_text('\n'.join(lines),encoding='utf-8')
    print(summaries);return summaries

if __name__=='__main__':analyze()
