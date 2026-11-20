import argparse
from host_runner import run
from act_kernel_timeout_v5 import plan
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--binding',required=True);p.add_argument('--ticket',required=True)
    p.add_argument('--closeout',action='store_true');a=p.parse_args()
    raise SystemExit(run(plan(a.binding),a.binding,a.ticket,only_closeout=a.closeout))
