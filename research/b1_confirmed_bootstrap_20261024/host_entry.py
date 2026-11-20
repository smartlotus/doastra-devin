"""Original retained guard calls this exact B1 controller or closeout entry."""
from pathlib import Path
import sys,argparse
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from research.b1_confirmed_bootstrap_20261024.host import run

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--binding',required=True);parser.add_argument('--ticket',required=True)
    parser.add_argument('--closeout',action='store_true');args=parser.parse_args()
    raise SystemExit(run(args.binding,args.ticket,args.closeout))
