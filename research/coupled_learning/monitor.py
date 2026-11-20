from research.angular_supervision.monitor import snapshot as prior
from research.p1_closeout import monitor as base
def snapshot(run):
    return prior(run).replace('N27 ANGULAR SUPERVISION','N30 COUPLED LEARNING').replace('Fixed work:4x200 updates;12 known-state continuations;zero teacher sampling.','Fixed work:4x200 updates;8 cut continuations (130/400 actions);zero teacher sampling.\nCheckpoint retains original/late/angular/coupled sampler streams.')
def main(argv=None):base.snapshot=snapshot;return base.main(argv)
