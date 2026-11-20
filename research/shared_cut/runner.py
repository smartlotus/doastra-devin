from pathlib import Path
from contextlib import contextmanager
from research.skill_recovery import common
from research.perception_lifecycle.probe import bound_release
from research.local_policy_edit import evaluation as original
from . import config,model
from .gpu import require_discrete


@contextmanager
def dedicated_backends():
    from spatial import backend as module
    previous=module.RealBackend
    identities=[]
    class DiscreteBackend(previous):
        def __init__(self,device='cuda',expected=None):
            super().__init__('cuda:0',expected)
            try:
                self.gpu_receipt=require_discrete(self);identities.append(self.gpu_receipt)
            except BaseException:bound_release(self);raise
    module.RealBackend=DiscreteBackend
    try:yield identities
    finally:module.RealBackend=previous


def cache_first(cfg,bank_run):
    from research.local_policy_edit.model import Server
    from research.late_supervision.data import query_window
    from research.rotation_reference.runner import arrays_digest
    bank_run=Path(bank_run);state=cfg['states'][0]
    saved=common.episode_unit(bank_run,'first_prediction','common_input')
    if saved:return saved
    bank_row,bank_data=common.episode_unit(bank_run,'bank',state['bank_key'])
    server=None
    try:
        server=Server(cfg,'base_6102',bank_run,'cuda:0')
        server.chunk(query_window(bank_data));t=server.trace[0]
        row={'input_sha256':bank_row['input_sha256'],'physical_sha256':bank_row['physical_sha256'],
             'base_sha256':cfg['base']['6102']['sha256'],'compute_device':'cuda:0','preparatory_prediction_requests':1}
        common.episode_unit(bank_run,'first_prediction','common_input',row=row,arrays={'z':t['z'],'base':t['base']})
        return common.episode_unit(bank_run,'first_prediction','common_input')
    finally:
        if server is not None:server.close()


def materialize(cfg):
    from research.failure_recovery.runner import bank
    run=Path(cfg['states'][0]['bank_run'])
    with common.worker_session(run,stage='common-cut source replay/input preparation',device='cuda'):
        with dedicated_backends() as identities:
            bank(cfg,run);cache_first(cfg,run)
            result=common.read_json(run/'RESULT.json');result['dedicated_gpu_checks']=identities
            common.write_json(run/'RESULT.json',result)
    print('Common cut/pixels/first prediction prepared;no branch outcomes or teacher denoising.')


def decide(cfg,rows):
    success={r['model'].rsplit('_',1)[0]:r['success'] for r in rows}
    cache=common.episode_unit(cfg['states'][0]['bank_run'],'first_prediction','common_input')[1]
    import numpy as np
    with np.load(cfg['patch_file'],allow_pickle=False) as f:patch=model.Patch({k:f[k] for k in f.files},6102)
    _,info=patch.apply(cache['z'],cache['base'],'one',first=True)
    active=info['weight']>0
    reading=('common_bank_gate_inactive' if not active else
             'incoming_bank_recovery_unresolved' if not success['base'] else
             'first_transplant_harm_observed' if not success['one'] else
             'later_correction_harm_observed' if not success['persistent'] else 'first_harm_not_isolated')
    return {'reading':reading,'first_intervention_active':active,'success':success,'scope':'one development bank;no population inference,confirmation or novelty'}


def execute(cfg,run,**kw):
    original.model.Server=model.Server;original.config.decide=decide
    with dedicated_backends() as identities:
        result=original.execute(cfg,run,**kw)
        result['dedicated_gpu_checks']=identities
        common.write_json(Path(run)/'RESULT.json',result);return result
