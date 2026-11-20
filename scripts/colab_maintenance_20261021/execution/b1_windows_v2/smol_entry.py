"""Independent Smol thin entry; shared frozen host runner remains unchanged."""
import argparse
from host_runner import run
from smol_adapter import Plan

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--binding',required=True);p.add_argument('--ticket',required=True)
    p.add_argument('--closeout',action='store_true');a=p.parse_args()
    raise SystemExit(run(Plan(),a.binding,a.ticket,only_closeout=a.closeout))
