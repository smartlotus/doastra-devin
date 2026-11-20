"""All original managed fields, native-style transactions and direct charges."""
import json
from .evidence import sha

TX_KEYS={'live_controls','live_physics','replay_controls','replay_physics','trial_controls','trial_physics','candidates','candidate_restores'}


def reconcile(c,run,budget,tx,totals=None):
    keys=set(c['collection_native_caps']);used=budget['used']
    if set(used)!=keys or not TX_KEYS<=keys or set(tx['caps'])!=keys:raise ValueError('managed counter set')
    if tx['pending'] is not None or any(r['status']!='COMPLETE_CONFIRMED' or any(r['unknown'].values()) for r in tx['transactions']):raise ValueError('UNKNOWN transaction')
    charged={k:0 for k in keys};confirmed={k:0 for k in keys};last=0
    for row in tx['transactions']:
        if row['id']!=last+1:raise ValueError('transaction order')
        last=row['id']
        for k,n in row['reserved'].items():
            if k not in TX_KEYS:raise ValueError('transaction/direct partition overlap')
            charged[k]+=n
        for k,n in row['confirmed'].items():confirmed[k]+=n
    if charged!=tx['charged'] or confirmed!=tx['confirmed'] or charged!=confirmed:raise ValueError('ledger sums')
    events=[json.loads(x) for x in (run/'EVENTS.jsonl').read_text(encoding='utf-8-sig').splitlines()]
    direct={k:0 for k in keys-TX_KEYS};callbacks={k:0 for k in keys}
    for event in events:
        if event['kind']=='direct_charge':
            if event['key'] not in direct:raise ValueError('direct partition')
            direct[event['key']]+=event['count']
        if event['kind']=='fake_callback':
            if event['real_native']!=0:raise ValueError('unexpected native callback')
            for k,n in event['counts'].items():callbacks[k]+=n
    for k in keys:
        if used[k]!=(charged[k] if k in TX_KEYS else direct[k]):raise ValueError('full counter drift:'+k)
        if c['kind']=='CPU_ONLY_PRODUCTION_CALLGRAPH_FIXTURE' and k!='sweeps' and used[k]!=callbacks[k]:raise ValueError('callback counter drift:'+k)
    if used['candidate_restores']!=used['candidates']:raise ValueError('candidate restore count')
    if totals is not None and used['sweeps']!=totals['sweeps']:raise ValueError('sweep provenance')
    return dict(transaction_fields=sorted(TX_KEYS),direct_fields=sorted(keys-TX_KEYS),managed_fields=len(keys))
