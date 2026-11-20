from research.p1_closeout import monitor as shared
from . import config
ORIGINAL=shared.snapshot
def snapshot(run):return ORIGINAL(run).replace('P1 research and paper closeout','N10 视觉修复后的固定权重复核')
def main(argv=None):
    args=list(argv or []);shared.snapshot=snapshot
    try:return shared.main(['--run',str(config.RUN)]+args)
    finally:shared.snapshot=ORIGINAL
