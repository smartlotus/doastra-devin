"""Bind Root's frozen finite policy to a real assigned job, never a guessed boot."""
import json
import time
import uuid
from pathlib import Path
from research.pusht_formal_eval_20261024.ledger import read, digest, file_sha, durable_new

TASK = 'ACT-RECOVERY351-20261027'


def require(value, message):
    if not value: raise ValueError(message)


def ref(root, path):
    path=Path(path).resolve(); root=Path(root).resolve()
    return dict(path=path.relative_to(root).as_posix(), bytes=path.stat().st_size, sha256=file_sha(path))


def asset(root, row):
    p=(Path(root)/row['path']).resolve();p.relative_to(Path(root).resolve())
    require(p.stat().st_size==row['bytes'] and file_sha(p)==row['sha256'], 'Bound asset differs: '+row['path'])
    return p


def policy(root):
    value=read(Path(root)/'DEPLOYMENT003.json')
    require(value['task_id']==TASK and value['assignments']==1 and value['replacements']==0,
            'Exact independent one-assignment task')
    require(value['budgets']==dict(setup_seconds=1800,worker_seconds=36000,
        closeout_reserve_seconds=1800,stop_grace_seconds=180,provider_seconds=37810,
        controls=351000,physics_steps=17550000,neural_queries=58617,
        new_qualification_queries=4,native_fixture_seconds=180,
        qualification_controls=49,qualification_physics=2450,qualification_renders=6), 'Root finite policy differs')
    for row in value['source']:
        asset(root,row)
    return value


def assignment(value, packet_sha):
    require(value.get('status')=='ROOT_VERIFIED_ACT_RECOVERY351_ACTUAL_ASSIGNMENT' and
            value.get('task_id')==TASK and value.get('source_packet_sha256')==packet_sha and
            value.get('resource_admitted') is True and value.get('replacement') is False,
            'Root actual assignment/resource/source receipt required')
    require(bool(value.get('provider_observation_sha256')) and bool(value.get('endpoint')),
            'Actual provider observation and endpoint required')
    require(str(uuid.UUID(value['notebook_uuid']))==value['notebook_uuid'],'Actual job UUID')
    return {k:value[k] for k in ('task_id','endpoint','notebook_uuid','source_packet_sha256')}


def bind(root):
    """Run under restored joint Python after real setup; zero model/native calls."""
    root=Path(root).resolve(); plan=policy(root)
    receipt=read(root/'ASSIGNMENT.json');boot=Path('/proc/sys/kernel/random/boot_id').read_text().strip()
    context=assignment(receipt,read(root/'PACKET_ORIGIN.json')['sha256'])
    require(read(root/'JOB_CONFIG.json')==context,'Actual job context changed')
    if receipt.get('boot_id') is not None: require(receipt['boot_id']==boot,'Observed boot differs')
    from ..evidence import Evidence
    from ..adapter import validate_scope, validate_closure
    evidence=Evidence(root,plan['inheritance'])
    validate_closure(read(asset(root,plan['closure'])),plan['inheritance']['sha256'])
    started=time.time()
    launch=read(root/'DEPLOYMENT_STARTED.json')
    require(started-launch['started_wall']<=1800,'Setup1800 exhausted; no worker admission')
    scope=dict(status='FROZEN_RECOVERY351',cpu_only=False,authorization_ref=plan['authority'],
        continuation_id='act384-suffix-recovery351-'+context['notebook_uuid'],
        inheritance=plan['inheritance'], original_contract_sha256=digest(evidence.value['contract']),
        original_decision_sha256=digest(evidence.value['decision']),unknown=evidence.value['unknown'],
        eligible=evidence.value['eligible'],denominator=384,historical_costs=evidence.value['historical_costs'],
        qualification=dict(policy='NEW_DEPLOYMENT_FOUR_QUERY_ORIGINAL_FIXTURE',already_spent_queries=12,
            new_query_cap=4,native_fixture_seconds=180),
        budget=dict(wall_seconds=36000,controls=351000,physics_steps=17550000,neural_queries=58617),
        old_run_reopened=False,confirmatory_statistics_allowed=False,
        deployment_identity=dict(notebook_uuid=context['notebook_uuid'],boot_id=boot),
        started_wall=started,source=plan['source'],closure=plan['closure'])
    validate_scope(scope,evidence)
    durable_new(root/'RECOVERY351_SCOPE.json',scope)
    old=read(root/'CONFIG.json')
    config=dict(scope=ref(root,root/'RECOVERY351_SCOPE.json'),job=ref(root,root/'JOB_CONFIG.json'),
        models=old['models'],training=old['training'],native_manifest=old['native_manifest'],
        runtime_manifest=old['runtime_manifest'],output='recovery351_work',terminal_output='recovery351_terminal',
        closeout_reserve_seconds=1800,stop_grace_seconds=180)
    durable_new(root/'RECOVERY351_CONFIG.json',config)
    durable_new(root/'LATE_BINDING.json',dict(scope=ref(root,root/'RECOVERY351_SCOPE.json'),
        config=ref(root,root/'RECOVERY351_CONFIG.json'),assignment=ref(root,root/'ASSIGNMENT.json'),
        actual_boot_id=boot,started_wall=started,scientific_calls=0))
    return config
