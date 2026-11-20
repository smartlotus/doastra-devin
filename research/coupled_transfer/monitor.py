from research.angular_supervision.monitor import snapshot as prior
from research.p1_closeout import monitor as base
def snapshot(run):
    return prior(run).replace('N27 ANGULAR SUPERVISION','N31 COUPLED TRANSFER').replace('/6','/4').replace('Fixed work:4x200 updates;12 known-state continuations;zero teacher sampling.','Fixed work:80 screen episodes;160 confirmation episodes only after frozen gate;zero training/teacher sampling.')
def main(argv=None):base.snapshot=snapshot;return base.main(argv)
