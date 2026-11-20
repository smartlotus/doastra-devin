"""Read-only F3 dashboard. It renders the run, it never controls it and never writes state."""
import sys
from research.p1_closeout import monitor as shared
from . import config

TITLE = 'F3 时间集成与计划尾 · 只读观察'
ORIGINAL_SNAPSHOT = shared.snapshot
LABELS = (('baseline_h6', '每六动作一询 · 跟随计划'), ('baseline_h1', '每步新观察 · 只执行第一条'),
          ('baseline_te', '每步新观察 · 时间集成'), ('P1 research and paper closeout', TITLE),
          ('G2 replay diagnostic', TITLE), ('G2 diagnostic ', 'F3 条件 '),
          ('F1 fresh-state feedback/noise comparison', TITLE),
          ('F2 队列截断与观察时效 · 只读观察', TITLE))


def render(run):
    text = ORIGINAL_SNAPSHOT(run)
    for stale, name in LABELS:
        text = text.replace(stale, name)
    return text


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
