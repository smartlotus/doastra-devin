"""Read-only F4 monitor; it never creates control files or changes a run."""
import sys
from research.p1_closeout import monitor as shared
from . import config
TITLE='F4 execution-aligned learning | READ-ONLY MONITOR'; ORIGINAL=shared.snapshot
def render(run):
    text=ORIGINAL(run)
    for old in ('P1 research and paper closeout','G2 replay diagnostic','F3 时间集成与计划尾'): text=text.replace(old,TITLE)
    return text
def main(argv=None):
    args=list(sys.argv[1:] if argv is None else argv)
    if '--run' not in args: args=['--run',str(config.RUN)]+args
    shared.snapshot=render
    try:return shared.main(args)
    finally:shared.snapshot=ORIGINAL
if __name__=='__main__': raise SystemExit(main())
