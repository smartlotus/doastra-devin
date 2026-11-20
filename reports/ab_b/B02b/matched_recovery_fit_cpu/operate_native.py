"""Qualify the mounted matched-exposure endpoints, then dispatch the fixed native matrix."""
import argparse
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import inspect
import json
from pathlib import Path
import sys

import entry as fit

HERE, ROOT = fit.HERE, fit.ROOT
sys.path.insert(0, str(HERE.parent/'native_calibration'))
import native_formal_entry as prior

base = prior.base
COMMON = fit.WORK.parent
QUAL_FIRST = COMMON/'matched_recovery_native_qualification_001'
QUAL_SECOND = COMMON/'matched_recovery_native_qualification_002'
QUAL_THIRD = COMMON/'matched_recovery_native_qualification_003'
QUAL = QUAL_THIRD
FORMAL = COMMON/'matched_recovery_native_formal_001'
NATIVE_REF = 'lotus30/doastra-ab-b-matched-recovery-native-20261116'
SHORT_REF = 'lotus30/doastra-ab-b-recovery-native-20261116'
MIB = 1024**2


def require(ok, message):
    if not ok:
        raise ValueError(message)


def programs(mode):
    output = prior.qualification.source_texts()
    output['native_calibration_worker.py'] = output.pop('native_cloud.py')
    worker = (HERE/'native_worker.py').read_text(encoding='utf-8')
    if mode == 'formal':
        old = "execution = dict(id=tag+'__'+root['id'], reset_seed=root['reset_seed'])"
        require(worker.count(old) == 1, 'native execution declaration differs')
        worker = worker.replace(old, "execution = dict(id=tag+'__'+root['id'], reset_seed=root['reset_seed'], draw_at_step=None)")
    output['matched_native_worker.py'] = worker
    return output


def wrapper():
    code = prior.wrapper_source()
    old = "run_module('ab_b.native_cloud'"
    require(code.count(old) == 1, 'accepted native wrapper entry changed')
    return code.replace(old, "run_module('ab_b.matched_native_worker'")


def source_identity(mode):
    return {name: sha256(code.encode()).hexdigest() for name, code in
            (programs(mode) | fit.sources()).items()}


def roster(frozen):
    old = base.read(HERE.parent/'native_calibration/FORMAL_FROZEN_002.json')
    hashes, seeds = set(old['forbidden_reset_sha256']), set(old['forbidden_reset_seeds'])
    hashes.update(row['physical_root_sha256'] for row in frozen['cache']['roots'])
    seeds.update(row['reset_seed'] for row in frozen['cache']['roots'])
    seeds.update(row['reset_seed'] for row in old['evaluation_roots'])
    documents = []
    for i in range(1, 5):
        folder = HERE.parent/f'native_calibration/formal002/shard_{i:02d}'
        path = folder/'drive_relay/AB_B_B02A_RESULT.json'
        item = base.read(path)
        receipt = base.read(folder/'ARCHIVE_ACCEPTANCE.json')
        require(item['status'] == 'COMPLETE' and item['contract_id'] == old['contract_id']
                and receipt['compact_result'] == base.proof(path)
                and receipt['provider_readback'] == 'FULL_BYTE_SHA256_PASS'
                and len(item['physical_roots']) == 6, 'prior native attempt identity differs')
        hashes.update(item['physical_roots'].values())
        documents.append(base.proof(path))
    seeds_new = frozen['development_reset_seeds']
    require(len(seeds_new) == len(set(seeds_new)) == 8 and not set(seeds_new)&seeds, 'known opened seed overlap')
    return dict(evaluation_roots=[dict(id=f'mr-r{i:02d}', reset_seed=seed)
                                 for i, seed in enumerate(seeds_new, 1)],
                forbidden_reset_sha256=sorted(hashes), forbidden_reset_seeds=sorted(seeds),
                source_registry=dict(formal=base.proof(HERE.parent/'native_calibration/FORMAL_FROZEN_002.json'),
                                     native_compacts=documents, recovery=frozen['cache']['validation']),
                coverage='Excludes prior comparable B and A03 physical hashes and known seeds in prior native registry. Unknown teacher-pretraining coverage is unresolved.')


def accepted_fit():
    frozen = fit.load()
    stage = fit.WORK/'shard_01'
    result_path = stage/'drive_relay/AB_B_B02A_RESULT.json'
    result = base.read(result_path)
    receipt = base.read(stage/'ARCHIVE_ACCEPTANCE.json')
    audit_path = HERE/'INDEPENDENT_FIT_AUDIT_001.json'
    audit = base.read(audit_path)
    require(audit['status'] == 'MATCHED_FIT_BYTES_SCHEDULES_AND_MAE_VERIFIED'
            and frozen['contract_id'] == result['contract_id'] == receipt['contract_id'] == audit['contract_id']
            and receipt['compute'] == audit['compute'] and receipt['uploaded'] == audit['archive']
            and receipt['compact_result'] == audit['compact'] == base.proof(result_path)
            and audit['endpoints'] == result['endpoints'], 'matched fit archive or audit differs')
    members = {row['path']: {key: row[key] for key in ('bytes','sha256')} for row in result['archive']['members']}
    heads = [dict(arm=row['arm'], seed=row['seed'], checkpoint=row['trained']['checkpoint'],
                  final_predictions=members[f"{row['arm']}_{row['seed']}_FINAL.npz"])
             for row in result['endpoints']]
    require([(row['seed'], row['arm']) for row in heads] ==
            [(seed, arm) for seed in frozen['seeds'] for arm in frozen['arms']], 'ordered matched fit roster differs')
    return frozen, receipt, heads, base.proof(audit_path)


def stage_limits(controls, queries, native, resets):
    return dict(controls=controls, physics_steps=controls*50, teacher_queries=0, teacher_nfe=0,
                fte_queries=queries, native_policy_queries=native, resets=resets, optimizer_updates=0)


def new_spec(mode):
    frozen, receipt, endpoints, audit = accepted_fit()
    old = base.read(HERE.parent/'native_calibration/FORMAL_FROZEN_002.json')
    names = ('teacher_manifest_sha256', 'teacher_sha256', 'environment_manifest_sha256', 'native_environment',
             'native_packet', 'mujoco_library_sha256', 'heads_manifest_sha256', 'so100_files', 'head_files',
             'teacher_files', 'encoder_tensor_sha256', 'accelerator', 'min_free_bytes', 'action_bounds_m',
             'B01_acceptance', 'input_manifest_sha256', 'sources', 'render_vendor')
    spec = {name: old[name] for name in names}
    qualification = base.read(HERE.parent/'native_calibration/FROZEN_001.json')
    spec.update(roster(frozen), schema='ab-b-matched-recovery-native-v1', mode=mode, execution_enabled=True,
        authorization_source=frozen['authorization_source'], fit_contract=frozen['contract_id'], fit_audit=audit,
        endpoints=endpoints, cache=frozen['cache'],
        fit_archive={key: receipt['uploaded'][key] for key in ('bytes','sha256')},
        kernel_sources=[frozen['cache']['compute']['ref']+'/1', receipt['compute']['ref']+'/1'],
        enable_gpu=True, enable_tpu=False, enable_internet=False, automatic_replay=False,
        engineering_reset_seed=qualification['engineering_reset_seed'],
        engineering_physical_root_sha256=qualification['engineering_physical_root_sha256'],
        cross_backend_max_abs_m=1e-5, plan=frozen['plan'],
        programs_sha256=source_identity(mode), wrapper_sha256=sha256(wrapper().encode()).hexdigest(),
        runtime_template=prior.runtime_template()[3], compiled_utc=datetime.now(timezone.utc).isoformat(),
        decision_rule=dict(require_complete_pairs=True, each_seed_net_rescues_minimum=1,
                           each_seed_historical_mae_ratio_maximum=1.05))
    require(spec['encoder_tensor_sha256'] == base.read(
            HERE.parent/'coverage_cache_cpu/cloud001/CONTRACT_FROZEN.json')['encoder_tensor_sha256'],
            'native encoder differs from CPU cache encoder')
    if mode == 'qualification':
        second = QUAL == QUAL_SECOND
        if second:
            record = HERE/'NATIVE_SAVE_USER_RECONCILIATION_002.json'
            value = base.read(record)
            require(value['status'] == 'USER_AND_AUTHENTICATED_OWN_INVENTORY_NO_MATCH'
                    and value['new_attempt'] == NATIVE_REF+'-qual-002', 'first Save reconciliation differs')
            spec['previous_save_disposition'] = base.proof(record)
        if QUAL == QUAL_THIRD:
            record = HERE/'NATIVE_SAVE_RECONCILIATION_003.json'
            value = base.read(record)
            require(value['status'] == 'HTTP400_AND_OWN_INVENTORY_NO_MATCH'
                    and value['new_ref'] == SHORT_REF+'-q03', 'second Save reconciliation differs')
            spec['previous_save_disposition'] = base.proof(record)
            reference = value['new_ref']
        else:
            reference = NATIVE_REF+('-qual-002' if second else '-qual-001')
        spec['shards'] = [dict(id=1, cloud_ref=reference, endpoint_indexes=list(range(4)),
                               active_seconds=600, lease_seconds=660, archive_cap_bytes=8*MIB,
                               limits=stage_limits(48, 12, 8, 12))]
    else:
        qual, pair = qualification_receipt()
        spec.update(qualification=qual, expected_paired_roots=pair,
                    timing_projection=dict(max_controls_per_shard=8000, prior_inclusive_seconds_per_control=.252754,
                                           multiplier=1.25, setup_allowance_seconds=360,
                                           projected_seconds=2887.54))
        spec['shards'] = [dict(id=i+1, cloud_ref=SHORT_REF+f'-e{i+1:02d}',
                               endpoint_indexes=[i], active_seconds=3100, lease_seconds=3200, archive_cap_bytes=64*MIB,
                               limits=stage_limits(8000, 1337, 1336, 8)) for i in range(4)]
    return spec


def qualification_receipt():
    directory = QUAL/'shard_01'
    source_path = directory/'drive_relay/AB_B_B02A_RESULT.json'
    compact = base.read(source_path)
    accepted = base.read(directory/'ARCHIVE_ACCEPTANCE.json')
    proof_path = HERE/'NATIVE_QUALIFICATION_001.json'
    audit = base.read(proof_path)
    require(audit['status'] == 'MATCHED_NATIVE_QUALIFICATION_VERIFIED'
            and accepted['compact_result'] == base.proof(source_path)
            and accepted['contract_id'] == compact['contract_id'] == audit['contract_id']
            and audit['physical_roots'] == compact['physical_roots']
            and accepted['provider_readback'] == 'FULL_BYTE_SHA256_PASS', 'accepted prospective reset qualification required')
    return base.proof(proof_path), audit['physical_roots']


def freeze(folder, mode):
    fit.admitted()
    require(not (folder/'STOP').exists() and not folder.exists(), 'native identity already exists or STOP')
    spec = new_spec(mode)
    body = prior.canonical(spec)
    require(len(body) < 48*1024, 'native contract exceeds relay bound')
    spec['contract_id'] = sha256(body).hexdigest()
    folder.mkdir()
    base.write(folder/'CONTRACT_FROZEN.json', spec)
    return dict(contract=spec['contract_id'], mode=mode, roots=len(spec['evaluation_roots']), shards=len(spec['shards']))


def load(folder):
    spec = base.read(folder/'CONTRACT_FROZEN.json')
    require(sha256(prior.canonical({k:v for k,v in spec.items() if k != 'contract_id'})).hexdigest() == spec['contract_id']
            and spec['programs_sha256'] == source_identity(spec['mode'])
            and spec['wrapper_sha256'] == sha256(wrapper().encode()).hexdigest()
            and spec['runtime_template'] == prior.runtime_template()[3], 'frozen native source or contract changed')
    return spec


def prepare(folder, spec, shard, target=None):
    fit.admitted()
    if target is None:
        target = folder/f'shard_{shard:02d}'
    stage = spec['shards'][shard-1]
    notebook = target/'notebook.ipynb'
    book, setup, lock, _ = prior.runtime_template()
    latest = (datetime.now(timezone.utc)+timedelta(hours=3)).isoformat()
    runtime = dict(spec, active_shard=shard, latest_compute_start_utc=latest, native_lock_function=lock)
    code = ("from datetime import datetime, timezone\nimport hashlib,json,subprocess,sys,tempfile\nfrom pathlib import Path\n"
            + '\n'.join(inspect.getsource(fn) for fn in (base.read, base.write, base.proof)) + '\n'
            + wrapper() + "\nwith tempfile.TemporaryDirectory(prefix='matched-native-code-') as temporary:\n"
            + "    source_root=Path(temporary)\n    (source_root/'ab_b').mkdir()\n"
            + f"    for name, text in {(setup | fit.sources())!r}.items():\n"
            + "        (source_root/name).write_text(text,encoding='utf-8')\n"
            + f"    for name, text in {programs(spec['mode'])!r}.items():\n"
            + "        (source_root/'ab_b'/name).write_text(text,encoding='utf-8')\n"
            + "    sys.path.insert(0,str(source_root))\n"
            + f"    cloud_job({runtime!r})\n")
    compile(code, 'matched-native', 'exec')
    target.mkdir()
    base.write(notebook, dict(nbformat=4, nbformat_minor=5, metadata=book['metadata'],
        cells=[dict(cell_type='code', id='matched-recovery-native', execution_count=None, outputs=[], metadata={},
                    source=code.splitlines(True))]))
    prepared = dict(contract_id=spec['contract_id'], shard=shard, ref=stage['cloud_ref'],
                    notebook=base.proof(notebook), sources=spec['sources'], kernel_sources=spec['kernel_sources'],
                    latest_compute_start_utc=latest, automatic_replay=False)
    base.write(target/'SHARD_PREPARED.json', prepared)
    return prepared


def renew_unsent(folder, spec, shard):
    fit.admitted()
    target = folder/f'shard_{shard:02d}'
    require(not (folder/'STOP').exists()
            and {path.name for path in target.iterdir()} == {'SHARD_PREPARED.json', 'notebook.ipynb'},
            'renewal is only for untouched, unsent notebook preparations')
    old = base.read(target/'SHARD_PREPARED.json')
    require(old['contract_id'] == spec['contract_id'] and old['shard'] == shard
            and old['notebook'] == base.proof(target/'notebook.ipynb')
            and old['ref'] == spec['shards'][shard-1]['cloud_ref']
            and datetime.now(timezone.utc) >= datetime.fromisoformat(old['latest_compute_start_utc']),
            'original expired preparation identity differs')
    history = folder/'preparation_history'
    history.mkdir(exist_ok=True)
    witness = history/f'shard_{shard:02d}_{old["notebook"]["sha256"][:16]}'
    staging = target.with_name(target.name+'_RENEW_PENDING')
    require(not witness.exists() and not staging.exists(), 'reconcile original renewal before repeating')
    new = prepare(folder, spec, shard, staging)
    original = base.read(target/'notebook.ipynb')
    expected = json.dumps(original).replace(old['latest_compute_start_utc'], new['latest_compute_start_utc'])
    require(json.dumps(base.read(staging/'notebook.ipynb')) == expected
            and {key: item for key, item in new.items() if key not in ('notebook', 'latest_compute_start_utc')}
                == {key: item for key, item in old.items() if key not in ('notebook', 'latest_compute_start_utc')},
            'renewal must change only the not-yet-started deadline')
    target.rename(witness)
    staging.rename(target)
    receipt = dict(status='EXPIRED_UNSENT_NOTEBOOK_DEADLINE_RENEWED', original=old, current=new,
                   archived_original=witness.relative_to(folder).as_posix(), provider_calls=0,
                   active_and_lease_caps_changed=False, science_changed=False, automatic_replay=False)
    base.write(target/'PREPARATION_REVISION_001.json', receipt)
    return receipt


def submit(folder, spec, shard):
    from research.b1_remaining_kaggle_20261025.batch_bridge import targeted_absence
    from research.b1_remaining_kaggle_20261025.dataset_transport import metadata
    from research.b1_remaining_kaggle_20261025.reference_dispatch import single_save_transport
    from research.kaggle_adapter_20261024.account import authenticated_api, normalized_quota
    from kagglesdk.kernels.types.kernels_api_service import ApiSaveKernelRequest, KernelExecutionType

    fit.admitted()
    target = folder/f'shard_{shard:02d}'
    stage = spec['shards'][shard-1]
    prep = base.read(target/'SHARD_PREPARED.json')
    require(not any(path.exists() for path in (folder/'STOP', target/'STOP', target/'SAVE_ATTEMPT.json'))
            and datetime.now(timezone.utc) < datetime.fromisoformat(prep['latest_compute_start_utc'])
            and prep['notebook'] == base.proof(target/'notebook.ipynb')
            and prep['ref'] == stage['cloud_ref'] and prep['contract_id'] == spec['contract_id']
            and prep['sources'] == spec['sources'] and prep['kernel_sources'] == spec['kernel_sources'],
            'STOP, expired preparation or existing native Save intent')
    transport = base.transport
    transport.verify_refreshable_delivery(ROOT, transport.checked_relay(ROOT, spec, folder))
    api = authenticated_api()
    for ref in spec['sources']:
        slug, version = ref.rsplit('/', 1)
        require(metadata(api, slug) == dict(private=True, version=int(version)), 'mounted dataset version differs')
    with api.build_kaggle_client() as client:
        quota = normalized_quota(client.kernels.kernels_api_client.get_accelerator_quota_statistics())['gpuQuota']
    budget = prior.quota_admission(spec, shard, quota)
    absence = targeted_absence(api, stage['cloud_ref'], {'ref':'lotus30/doastra-ab-b-so100-preflight-20261110-001'})
    base.write(target/'SAVE_ATTEMPT.json', dict(prep, quota=quota, budget=budget, absence=absence,
                                                at=datetime.now(timezone.utc).isoformat()))
    request = ApiSaveKernelRequest()
    request.slug, request.new_title = stage['cloud_ref'], stage['cloud_ref'].split('/')[1]
    request.text = (target/'notebook.ipynb').read_text(encoding='utf-8')
    request.language, request.kernel_type, request.is_private = 'python', 'notebook', True
    request.enable_gpu, request.enable_tpu, request.enable_internet = True, False, False
    request.machine_shape, request.session_timeout_seconds = 'NvidiaTeslaT4', stage['lease_seconds']
    request.dataset_data_sources, request.kernel_data_sources = spec['sources'], spec['kernel_sources']
    request.kernel_execution_type = KernelExecutionType.SAVE_AND_RUN_ALL
    with api.build_kaggle_client() as client, single_save_transport(client):
        saved = client.kernels.kernels_api_client.save_kernel(request).to_dict()
    base.write(target/'SAVE_RESPONSE.json', saved)
    require(saved['versionNumber'] == 1 and saved['ref'] == '/code/'+stage['cloud_ref'], 'reconcile original native Save')
    return {k:saved[k] for k in ('ref', 'kernelId', 'versionNumber')}


def operation(mode, op, shard):
    folder = QUAL if mode == 'qualification' else FORMAL
    prior.configure()
    base.transport.B02A = folder.relative_to(ROOT)
    if op == 'freeze':
        return freeze(folder, mode)
    spec = load(folder)
    if op == 'prepare':
        return prepare(folder, spec, shard)
    if op == 'bind-relay':
        return base.transport.bind_relay(ROOT, spec, folder, 'e74fae5602e6261253e4d8cd6471a60b20ebe5e9')
    target = folder/f'shard_{shard:02d}'
    with base.transport.relay_module(ROOT).writer(folder/f'control_shard_{shard:02d}'):
        if op == 'renew-unsent':
            return renew_unsent(folder, spec, shard)
        if op == 'submit':
            try:
                return submit(folder, spec, shard)
            except Exception as error:
                failure = target/'SAVE_ERROR.json'
                if (target/'SAVE_ATTEMPT.json').exists() and not (target/'SAVE_RESPONSE.json').exists() and not failure.exists():
                    response = getattr(error, 'response', None)
                    # Keep only safe categories. An error response can include URLs.
                    body = response.text.lower() if response is not None else ''
                    categories = [name for name in ('quota','capacity','accelerator','permission','gpu',
                                   'machine','validation','timeout','forbidden','limit','not found') if name in body]
                    base.write(failure, dict(error_type=type(error).__name__,
                        http_status=getattr(response, 'status_code', None), diagnostic_categories=categories,
                        observed_utc=datetime.now(timezone.utc).isoformat(), automatic_replay=False))
                raise
        if op == 'publish':
            return base.transport.publish_shard(ROOT, spec, shard, target, True)
        if (target/'ARCHIVE_ACCEPTANCE.json').exists():
            return base.read(target/'ARCHIVE_ACCEPTANCE.json')
        if (target/'drive_relay/TRANSFER_ATTEMPT.json').exists():
            return base.transport.observe_shard(ROOT, spec, shard, target)
        sys.path.insert(0, str(HERE.parent))
        import watch_formal
        return watch_formal.read_once(target)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('mode', choices=('qualification','formal'))
    cli.add_argument('op', choices=('freeze','prepare','renew-unsent','bind-relay','submit','publish','observe'))
    cli.add_argument('--shard', type=int, default=1)
    cli.add_argument('--qualification-revision', type=int, choices=(1, 2, 3), default=3)
    args = cli.parse_args()
    QUAL = (QUAL_FIRST, QUAL_SECOND, QUAL_THIRD)[args.qualification_revision-1]
    try:
        print(json.dumps(operation(args.mode, args.op, args.shard), indent=2))
    except Exception as error:
        msg = str(error) if isinstance(error, (ValueError, RuntimeError)) and not hasattr(error,'response') else None
        print(json.dumps(dict(error_type=type(error).__name__, safe_detail=msg)))
        raise SystemExit(1) from None
