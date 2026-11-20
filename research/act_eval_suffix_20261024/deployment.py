"""Bind an immutable prospective configuration to one actual assigned VM."""
from pathlib import Path
import uuid
from research.pusht_formal_eval_20261024.ledger import read,file_sha,digest,durable_new

MODULES=('continuation','evaluate','worker','run_worker','cloud_job','job_launcher',
         'small_bundle','closeout','deployment','bootstrap','outer_launcher')


def sources(root,config):
    root=Path(root).resolve()
    required={'research/act_eval_suffix_20261024/'+name+'.py' for name in MODULES}
    if 'resume_prefix' in config:
        required|={'research/act_eval_resume_20261024/'+name+'.py' for name in ('restore','preload')}
    if not required<=set(config['source_sha256']):raise ValueError('Actual suffix consumer source closure required')
    for name,sha in config['source_sha256'].items():
        path=(root/name).resolve();path.relative_to(root)
        if file_sha(path)!=sha:raise ValueError('Frozen suffix source changed: '+name)


def static_config(base):
    base=Path(base).resolve();plan=read(base/'BOOTSTRAP_PLAN.json');row=plan['config']
    if row['path']!='CONFIG.json':raise ValueError('Original static configuration path required')
    path=base/'CONFIG.json'
    if path.stat().st_size!=row['bytes'] or file_sha(path)!=row['sha256']:
        raise ValueError('Original static configuration changed')
    config=read(path)
    if 'deployment_identity' in config:raise ValueError('Static configuration cannot guess deployment identity')
    return config


def identity(base):
    job=read(Path(base)/'JOB_CONFIG.json')
    actual=dict(notebook_uuid=job['notebook_uuid'],boot_id=Path('/proc/sys/kernel/random/boot_id').read_text().strip())
    for value in actual.values():
        if str(uuid.UUID(value))!=value:raise ValueError('Actual canonical UUIDs required')
    return actual


def bind(base):
    base=Path(base).resolve();config=static_config(base);sources(base,config)
    deployed=dict(config,deployment_identity=identity(base))
    # Both files are new; interrupted binding is preserved and never retried in place.
    durable_new(base/'CONFIG_DEPLOYED.json',deployed)
    durable_new(base/'DEPLOYMENT_BINDING.json',dict(static_sha256=file_sha(base/'CONFIG.json'),
        job_sha256=file_sha(base/'JOB_CONFIG.json'),deployed_digest=digest(deployed),
        deployment_identity=deployed['deployment_identity']))
    return deployed


def validate(base,config):
    base=Path(base).resolve();expected=dict(static_config(base),deployment_identity=identity(base))
    if config!=expected or read(base/'CONFIG_DEPLOYED.json')!=config:
        raise ValueError('Exact immutable deployment configuration required')
    receipt=read(base/'DEPLOYMENT_BINDING.json')
    if receipt!=dict(static_sha256=file_sha(base/'CONFIG.json'),job_sha256=file_sha(base/'JOB_CONFIG.json'),
                     deployed_digest=digest(config),deployment_identity=expected['deployment_identity']):
        raise ValueError('Actual deployment receipt differs')
    sources(base,config)
