"""Finite formal child for the existing host lifecycle; never assigns a VM."""
import argparse
import importlib.util
from pathlib import Path
import shutil
from research.pusht_act_pool_20261021.portable_unit.manifest import read, sha, atomic
from .inputs import ready


def execute(config_path):
    cfg = read(config_path); root = Path(cfg['package_root']); contract = root/cfg['contract_path']
    c = read(contract)
    ready(root,c)  # Reject UNBOUND before credentials, model construction or native calls.
    if sha(contract) != cfg['contract_sha256']:
        raise ValueError('Frozen formal contract differs')
    if sha(cfg['transport_path']) != cfg['transport_sha256']:
        raise ValueError('Frozen producer source differs')
    spec = importlib.util.spec_from_file_location('mx_formal_transport',cfg['transport_path'])
    tr = importlib.util.module_from_spec(spec); spec.loader.exec_module(tr)
    auth = tr.ShortAuth(cfg['access_path']); api = tr.DriveAPI(auth)
    run = Path(cfg['run_root']); resume=cfg.get('resume',False)
    if type(resume) is not bool:
        raise ValueError('Explicit resume boolean required')
    if resume:
        identity=read(run/'IDENTITY.json')
        if identity['contract_sha256'] != cfg['contract_sha256'] or (run/'FAILURE.json').exists() or (run/'RESULT.json').exists():
            raise ValueError('Only unchanged clean-paused run may resume')
        if (run/'STOP').exists():
            raise ValueError('Explicit owner must clear the pause request before resume')
    else:
        run.mkdir(parents=True,exist_ok=False)
    store = tr.Store(api,private=run/'private'); store.bind_namespace(cfg['namespace'],'mx01')
    from .access_worker import BoundaryAccess
    access=BoundaryAccess(cfg,run,auth,store)
    limits = cfg['storage']
    for k in ('max_output_bytes','min_free_bytes','checkpoint_reserve_bytes'):
        if type(limits.get(k)) is not int or limits[k] <= 0:
            raise ValueError('Explicit storage capacity required')
    def storage(extra=0):
        auth.bearer()
        reserve = max(extra,limits['checkpoint_reserve_bytes'])
        used = sum(p.stat().st_size for p in run.rglob('*') if p.is_file())
        if used+reserve > limits['max_output_bytes'] or shutil.disk_usage(run).free < limits['min_free_bytes']+reserve:
            raise RuntimeError('Cannot preserve next complete generation')
    def publish(path,label):
        storage(); path = Path(path)
        result = store.put(path,'mx01','MX-FORMAL-'+cfg['contract_sha256'][:12]+'-'+label,sha(path),path.stat().st_size)
        if result.get('tier') != 'PROVIDER_API_FULL_BYTE_SHA256_READBACK' or result.get('sha256') != sha(path):
            raise ValueError('Provider full readback required')
        return result
    from .train import run as train
    from .native import run as evaluate
    try:
        if not resume:
            atomic(run/'IDENTITY.json',dict(contract_sha256=cfg['contract_sha256'],endpoint=cfg['endpoint']))
            publish(run/'IDENTITY.json','PROBE')
        if not (run/'PREFIX_ACCEPTANCE.json').exists():
            if (run/'prefix').exists():raise ValueError('Opened prefix without acceptance cannot replay')
            from .prefix import run as prefix
            access.boundary('initial','PREFIX-INIT')
            result=prefix(root,contract,run/'prefix',publish,storage)
            atomic(run/'PREFIX_ACCEPTANCE.json',dict(status=result['status'],result_sha256=sha(run/'prefix/RESULT.json'),provider_receipts=result['provider_receipts']))
        else:
            prior=read(run/'PREFIX_ACCEPTANCE.json')
            if prior['status']!='MX_SAME_RUNTIME_PREFIX_PASS' or sha(run/'prefix/RESULT.json')!=prior['result_sha256']:
                raise ValueError('Prefix acceptance changed')
        for arm in c['arms']:
            storage()
            directory=run/'training'/arm
            if (directory/'FINAL.json').exists():
                final=read(directory/'FINAL.json')
                if final['step'] != 250 or sha(final['checkpoint']) != final['provider']['sha256']:
                    raise ValueError('Completed arm changed')
                continue
            access.boundary('initial',arm+'-INIT')
            checkpoint=read(directory/'STATUS.json')['checkpoint'] if resume and (directory/'STATUS.json').exists() else None
            result = train(root,contract,directory,arm,publish,resume=checkpoint,guard=auth.bearer,boundary=access.boundary)
            if result['status'] == 'PAUSED':
                return result
        finals={a:read(run/'training'/a/'FINAL.json') for a in c['arms']}
        if finals['C0']['theta0'] != finals['C1']['theta0']:
            raise ValueError('Different arm initializations')
        for a,value in finals.items():
            if value['counts'] != dict(current_forward=250,anchor_forward=250,backward=250,optimizer_returned=250,zero_latent_verified=500):
                raise ValueError('Formal arm counters differ')
        for step in range(1,251):
            paired=[read(run/'training'/a/f'STEP_{step:04}.json')['inputs'] for a in c['arms']]
            if paired[0] != paired[1]:
                raise ValueError('Paired sampler/input mismatch at step '+str(step))
        access.boundary('initial','EVALUATION-INIT')
        result = evaluate(root,contract,run/'evaluation',run/'training',publish,storage,boundary=access.boundary)
        if result['status']=='PAUSED_AT_EPISODE_BOUNDARY':
            return result
        access.boundary('save','FINAL',save_only=True)
        atomic(run/'RESULT.json',dict(result=result,release='EXACT_ORIGINAL_HOST_MUST_CONFIRM',
               independent_post_release_readback='REQUIRED',endpoint=cfg['endpoint']))
        publish(run/'RESULT.json','RESULT')
        return result
    except BaseException as exc:
        atomic(run/'FAILURE.json',dict(status='FAILED_NO_AUTOMATIC_REPLAY',error_type=type(exc).__name__,endpoint=cfg['endpoint']))
        publish(run/'FAILURE.json','FAILURE')
        raise


if __name__ == '__main__':
    parser=argparse.ArgumentParser();parser.add_argument('config');args=parser.parse_args()
    print(execute(args.config))
