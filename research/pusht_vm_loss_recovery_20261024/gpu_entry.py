from pathlib import Path
import argparse
import sys
ROOT=Path(__file__).resolve().parents[2]; sys.path.insert(0,str(ROOT))
from research.pusht_vm_loss_recovery_20261024.recovery_host import run

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--binding',required=True);p.add_argument('--ticket',required=True)
    p.add_argument('--closeout',action='store_true');a=p.parse_args()
    raise SystemExit(run(a.binding,a.ticket,only_closeout=a.closeout))
