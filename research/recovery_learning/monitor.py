from research.angular_supervision.monitor import snapshot as prior
from research.p1_closeout import monitor as base

def snapshot(run):
    return prior(run).replace('N27 ANGULAR SUPERVISION','N33 RECOVERY LEARNING').replace('estimate:', 'hard cap:').replace('(advisory, no time stop)', '(cumulative hard stop)').replace('Fixed work:4x200 updates;12 known-state continuations;zero teacher sampling.','Fixed work:4x200 updates;12 known-state continuations;53 recovery contexts;zero new teacher sampling.\nCumulative HARD caps: encoding120s, each training120s, evaluation600s. Five sampler streams retained.')
def main(argv=None):base.snapshot=snapshot;return base.main(argv)
