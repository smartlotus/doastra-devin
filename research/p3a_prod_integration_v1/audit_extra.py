"""Read-only SQL and independent callback counters for every managed field."""
import json
import sqlite3
from . import io

TX_KEYS={'live_controls','live_physics','replay_controls','replay_physics','trial_controls','trial_physics','candidates','candidate_restores'}


def full_counter_audit(c,b,folder,budget):
    keys=set(c['collection_native_caps']);used=budget['used']
    if set(used)!=keys or not TX_KEYS<=keys:raise ValueError('managed counter set')
    charged={k:0 for k in keys};confirmed={k:0 for k in keys}
    with sqlite3.connect('file:'+str(folder/'native_transactions/calls.db').replace('\\','/')+'?mode=ro',uri=True) as db:
        for ident,r,a,status in db.execute('SELECT id,reserved,confirmed,status FROM tx ORDER BY id'):
            if status!='COMPLETE':raise ValueError('UNKNOWN SQL transaction')
            for k,v in json.loads(r).items():charged[k]+=v
            for k,v in json.loads(a).items():confirmed[k]+=v
    if charged!=confirmed:raise ValueError('SQL charged/confirmed')
    events=[json.loads(line) for line in (b.run/'EVENTS.jsonl').read_text().splitlines()]
    direct={k:0 for k in keys-TX_KEYS};callbacks={k:0 for k in keys}
    for row in events:
        if row['kind']=='direct_charge':
            if row['key'] not in direct:raise ValueError('direct/transaction overlap')
            direct[row['key']]+=row['count']
        if row['kind']=='fake_callback':
            if row['real_native']!=0:raise ValueError('Unexpected native execution')
            for k,v in row['counts'].items():callbacks[k]+=v
    for k in keys:
        expected=charged[k] if k in TX_KEYS else direct[k]
        if used[k]!=expected:raise ValueError('full counter drift:'+k)
        if k!='sweeps' and used[k]!=callbacks[k]:raise ValueError('callback counter drift:'+k)
    io.STORE.event('full_counter_audit',fields=sorted(keys),transaction_fields=sorted(TX_KEYS),real_native=0)
