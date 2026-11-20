from pathlib import Path
import sys,argparse
sys.path.insert(0,str(Path(__file__).resolve().parent))
from adapter import Plan
from host_runner import run
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--binding',required=True);p.add_argument('--ticket',required=True);p.add_argument('--closeout',action='store_true');a=p.parse_args()
    raise SystemExit(run(Plan(),a.binding,a.ticket,only_closeout=a.closeout))
