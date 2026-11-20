from research.angular_supervision.monitor import snapshot as base_snapshot
from research.p1_closeout import monitor as base
def snapshot(run):return base_snapshot(run).replace('N27 ANGULAR SUPERVISION','N29 COUPLED GOAL TEACHER').replace('Fixed work:4x200 updates;12 known-state continuations;zero teacher sampling.','Fixed work:1 bank + 1 teacher continuation;42 hard query attempts;zero training.')
def main(argv=None):base.snapshot=snapshot;return base.main(argv)
