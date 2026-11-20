"""Descriptive known-state pilot counts;no iid uncertainty or significance claim."""
from pathlib import Path
import json


def main():
    folder=Path(__file__).resolve().parent;out={}
    for file in ('development_local_pilot.json','development_factor_pilot.json'):
        a=json.loads((folder/file).read_text())
        if a['status']!='PASS' or a['episodes']!=18:raise ValueError('complete known-state audit required')
        groups={}
        for row in a['behavior']:
            arm=row['model'].rsplit('_',1)[0];kind='retention' if row['state_id']=='retention_coupled' else 'recovery'
            entry=groups.setdefault(arm,{}).setdefault(kind,{'successes':0,'n':0})
            entry['n']+=1;entry['successes']+=int(row['success'])
        out[file]=groups
    expected={'development_local_pilot.json':{'base':(0,2),'ungated':(4,1),'gated':(2,2)},
              'development_factor_pilot.json':{'harddemo':(4,2),'softself':(1,2),'hardself':(4,2)}}
    for file,arms in expected.items():
        for arm,(recovery,retention) in arms.items():
            if out[file][arm]['recovery']!={'successes':recovery,'n':4} or out[file][arm]['retention']!={'successes':retention,'n':2}:raise ValueError('reported developmental count differs')
    result={'counts':out,'scope':'36 actual known-state continuations;historical soft/demo reused explicitly,not six extra repeats;not independent confirmation or population rates'}
    (folder/'reproduced_development.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print('Developmental counts reproduced:36 real units,known recovery/retention denominators kept separate.')
    return result


if __name__=='__main__':main()
