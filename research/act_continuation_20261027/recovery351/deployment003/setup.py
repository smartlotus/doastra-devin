"""Reuse original environment/model restorers, then worker002; no new scheduler."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import time
from research.pusht_formal_eval_20261024.ledger import read, durable_new
from .binding import policy,asset,require,bind


def restore(root):
    root=Path(root).resolve();plan=policy(root);old=read(root/'BOOTSTRAP_PLAN.json');cfg=read(root/'CONFIG.json')
    from research.pusht_formal_act_20261024.portable_unit.access_boundary import from_manifest,ScopedStop
    from research.pusht_formal_act_20261024.portable_unit.provider_persistence import Publisher
    boundary=from_manifest(root,read(asset(root,cfg['runtime_manifest'])))
    publisher=Publisher.from_manifest(root,read(asset(root,cfg['runtime_manifest'])),boundary)
    deadline=read(root/'DEPLOYMENT_STARTED.json')['started_wall']+1800
    def stop():
        if (root/'STOP').exists() or time.time()>=deadline: raise ScopedStop('STOP/setup deadline')
    def get(proof,target):
        from research.pusht_formal_eval_20261024.range_inputs import restore_input
        stop();restore_input(proof,target,publisher.store.api,boundary);stop()
    from research.pusht_formal_eval_20261024 import restore_environment
    from research.act_eval_suffix_kaggle_20261026.prospective_mainline004_prefix_order.expanded_restore import make_restore
    runtime=read(root/'DEPLOYMENT_RUNTIME.json')
    restore_env=make_restore(runtime['training_mount'],restore_environment,plan['training_archive_provenance'])
    python,receipt=restore_env(root,old['training_environment'],old['native_environment'],
        read(asset(root,old['environment_metadata'])),read(asset(root,old['environment_archive_metadata'])),get,stop)
    for row in old['downloads']:
        path=root/row['asset']['path'];path.parent.mkdir(parents=True,exist_ok=True)
        require(not path.exists(),'No bootstrap download replay');get(row['provider'],path);asset(root,row['asset'])
    from research.pusht_formal_eval_20261024.restore_model import restore as restore_model
    training=read(asset(root,cfg['training']))
    for key,bindings in cfg['models'].items():
        stop();inputs=old['model_inputs'][key]
        actual=restore_model(root,Path(bindings['model_manifest']['path']).parent,
            asset(root,inputs['model_manifest']),asset(root,inputs['model_provider_ref']),
            {k:bindings[k]['path'] for k in ('data_manifest','config','backbone')},training,key,get)
        require(actual==bindings,'Restored original model binding differs')
    durable_new(root/'RECOVERY351_SETUP.json',dict(python=str(python),environment=receipt,
        completed_wall=time.time(),model_constructions=0,native_calls=0))


def run(root):
    root=Path(root).resolve();policy(root)
    from research.act_eval_suffix_kaggle_20261026.prospective_mainline001.owned import supervise
    remaining=read(root/'DEPLOYMENT_STARTED.json')['started_wall']+1800-time.time()
    require(remaining>0,'Setup budget exhausted before restore')
    with (root/'RESTORE.log').open('xb') as log:
        supervise([sys.executable,'-B','-m',__package__+'.setup','restore','--root',str(root)],
            root/'STOP',remaining,grace=min(180,remaining),cwd=root,stdout=log,stderr=subprocess.STDOUT)
    python=read(root/'RECOVERY351_SETUP.json')['python']
    os.execv(python,[python,'-B','-m',__package__+'.setup','bind-and-run','--root',str(root)])


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=('run','restore','bind-and-run'))
    p.add_argument('--root',type=Path,required=True);a=p.parse_args()
    if a.mode=='restore':return restore(a.root)
    if a.mode=='run':return run(a.root)
    bind(a.root)
    os.execv(sys.executable,[sys.executable,'-B','-m',
        'research.act_continuation_20261027.recovery351.worker002.supervisor',
        '--root',str(a.root),'--config',str(a.root/'RECOVERY351_CONFIG.json')])


if __name__=='__main__':main()
