import argparse,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'scripts/colab_maintenance_20261021/execution/b1_windows_v2'))
sys.path.insert(0,str(ROOT))
from host_runner import run
from research.pi0_min_train_20261021.runtime_r3.host_adapter import Plan
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--binding',required=True);p.add_argument('--ticket',required=True);p.add_argument('--closeout',action='store_true');a=p.parse_args()
 raise SystemExit(run(Plan(),a.binding,a.ticket,only_closeout=a.closeout))
