from research.angular_supervision.monitor import snapshot as prior
from research.p1_closeout import monitor as base
from pathlib import Path
def snapshot(run):
    text=prior(run).replace('N27 ANGULAR SUPERVISION','N32 REAL-FAILURE RECOVERY').replace('/6','/2').replace('Fixed work:4x200 updates;12 known-state continuations;zero teacher sampling.','Fixed work:2 genuine loss states;4 continuations;134 DDPM100 attempts/134 student forwards;0 training/new resets.')
    state=base.read(Path(run)/'PIPELINE_STATE.json');hb=base.read(Path(state.get('current_run',run))/'heartbeat.json')
    return text+'\nCell:'+str(hb.get('cell_id','--'))+' | Arm:'+str(hb.get('arm','--'))
def main(argv=None):base.snapshot=snapshot;return base.main(argv)
