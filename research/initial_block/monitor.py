from research.angular_supervision.monitor import snapshot as prior_snapshot
from research.p1_closeout import monitor as base


def snapshot(run):
    text=prior_snapshot(run).replace('N27 ANGULAR SUPERVISION','N28 INITIAL TEACHER BLOCK').replace('/6','/1')
    return text.replace('Fixed work:4x200 updates;12 known-state continuations;zero teacher sampling.','Fixed work:4 continuations;only first6 actions replaced;zero new training/teacher sampling.')


def main(argv=None):
    base.snapshot=snapshot
    return base.main(argv)
