from research.angular_supervision.features import execute as encode,validate_masks
from .runtime import progress
def execute(cfg,run):
    result=encode(cfg,run)
    progress(run,'N30 qualified coupled input features',samples_done=result['samples'],samples_planned=12)
    return result
