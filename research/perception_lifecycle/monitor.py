from research.p1_closeout import monitor as shared
from . import config
ORIGINAL=shared.snapshot
def snapshot(run):return ORIGINAL(run).replace('P1 research and paper closeout','N9 视觉生命周期 / 无动作诊断')
def main(argv=None):
    args=list(argv or []);shared.snapshot=snapshot
    try:return shared.main(['--run',str(config.RUN)]+args)
    finally:shared.snapshot=ORIGINAL
