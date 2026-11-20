"""Read-only F2 dashboard. It renders the run, it never controls it and never writes state."""
import sys
from research.p1_closeout import monitor as shared
from . import config

TITLE = 'F2 队列截断与观察时效 · 只读观察'
ORIGINAL_SNAPSHOT = shared.snapshot


def render(run):
    """The shared snapshot carries the P1 title and the runner labels each stage as a G2 diagnostic."""
    text = ORIGINAL_SNAPSHOT(run)
    for stale in ('P1 research and paper closeout', 'G2 replay diagnostic',
                  'F1 fresh-state feedback/noise comparison'):
        text = text.replace(stale, TITLE)
    return text.replace('G2 diagnostic ', 'F2 条件 ')


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    if '--run' not in args:
        args = ['--run', str(config.RUN)] + args
    shared.snapshot = render
    try:
        return shared.main(args)
    finally:
        shared.snapshot = ORIGINAL_SNAPSHOT


if __name__ == '__main__':
    raise SystemExit(main())
