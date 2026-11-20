"""Guard child for explicit ACT/MX/Can V3 mappings; no old consumer edits."""
import argparse
from host_runner import run
from successor_v3 import plan_for

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--binding',required=True);p.add_argument('--ticket',required=True)
    p.add_argument('--closeout',action='store_true');a=p.parse_args()
    raise SystemExit(run(plan_for(a.binding),a.binding,a.ticket,only_closeout=a.closeout))
