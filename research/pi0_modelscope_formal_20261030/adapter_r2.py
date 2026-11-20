"""Fresh Base/native49+6/Base12/train250/candidate12 on an admitted HIP session, NAS-durable.

Body identical to the pinned research/pi0_modelscope_formal_20261028/adapter.py except for the
provider: the Drive-era Storage is replaced by ModelScopeStorage, which holds the same commit
contract (one generation per digest, full-byte independent readback, tier claim).  The scientific
budget is untouched - fixed 250 updates, effective batch 1, 24 registered episodes.
"""
from pathlib import Path
import os
import shutil
import subprocess
import sys

from .admission_r2 import read, sha, validate
from .storage_r2 import ModelScopeStorage


def after_training(saved):
    if saved['status'] == 'TRAINING250_DURABLE' and saved['step'] == 250:
        return 'CANDIDATE12'
    if saved['status'] == 'PAUSED_DURABLE' and type(saved['step']) is int and 0 <= saved['step'] < 250:
        return 'PAUSED_NO_CANDIDATE'
    raise ValueError('No candidate after incomplete/UNKNOWN/unexpected training state')


def prepare_base(root, data, qb):
    """New HIP-specific initialization, unchanged original model and loss classes."""
    import torch
    from research.pi0_min_train_20261021.core import (Processor, load_tokenizer, make_config,
                                                      policy_class, strict_load, verify_environment)
    from research.pi0_min_train_20261021.science_next.data import CommonData
    from research.pi0_min_train_20261021.science_train_v1.caller import seed_training
    from research.pi0_min_train_20261021.worker import tensor_sha
    if not isinstance(data, CommonData):
        raise TypeError('Actual CommonData required')
    if not torch.version.hip or not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError('Real Linux HIP BF16 required')
    env = Path(qb['environment'])
    prior = read(env / 'tensor_result.json')
    props = torch.cuda.get_device_properties(0)
    if (torch.__version__, torch.version.hip, props.name, getattr(props, 'gcnArchName', None)) != \
            (prior['torch'], prior['hip'], prior['name'], prior['architecture']):
        raise ValueError('HIP environment differs from actual qualification')
    frozen = subprocess.run([sys.executable, '-m', 'pip', 'freeze', '--all'], capture_output=True,
                            check=True, timeout=60)
    if frozen.stdout.strip() != (env / 'pip_freeze.stdout').read_bytes().strip():
        raise ValueError('Qualified Python environment changed')
    verify_environment(root)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    seed_training()
    root = Path(root)
    proc = Processor(data.stats, load_tokenizer(root / 'tokenizer', read(root / 'TOKENIZER_FILES.json')))
    cfg = make_config(root / 'base/config.json', 'cpu')
    cfg.scheduler_warmup_steps = 25
    cfg.scheduler_decay_steps = 250
    model = policy_class()(cfg)
    loading = strict_load(model, root / 'base/model.safetensors', read(root / 'ASSET_REVISIONS.json')['weight_sha256'])
    model.to('cuda')
    model.config.device = 'cuda'
    model.eval()
    return dict(model=model, processor=proc, loading=loading,
                official_trainable_hashes={n: tensor_sha(p) for n, p in model.named_parameters() if p.requires_grad})


def execute(root, binding_path, contract_path):
    if sys.platform != 'linux':
        raise RuntimeError('Linux only before model imports')
    root = Path(root).resolve()
    b = read(binding_path)
    contract_path = Path(contract_path).resolve()
    boundary, qb, grant = validate(root, b, contract_path)
    if shutil.disk_usage(root).free < 15 * 1024 ** 3:
        raise OSError('3GiB floor plus 12GiB checkpoint reserve required')
    os.environ.update(OMP_NUM_THREADS='2', MKL_NUM_THREADS='2', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    # All production dependencies are direct, actual classes; no injectable factory.
    from research.pi0_min_train_20261021.core import write
    from research.pi0_min_train_20261021.platform_v1.phase import base_ready, endpoint, terminal
    from research.pi0_min_train_20261021.science_next.adapter import Server
    from research.pi0_min_train_20261021.science_train_v1.backend import Pi0Backend
    from research.pi0_min_train_20261021.science_train_v1.caller import admitted_data, seed_training
    from research.pi0_min_train_20261021.science_train_v1.engine import run as train
    from research.pi0_min_train_20261021.science_train_v1.state import REAL, Checkpoints, Provider, digest
    from research.pi0_min_train_20261021.science_phase_v1.proofs import Proofs, writer
    from research.pi0_min_train_20261021.worker import tensor_sha
    from research.pi0_modelscope_native_20261028.gate import integrated_qualification
    c = read(contract_path)
    identity = dict(scientific_contract_sha256=sha(contract_path), data_manifest_sha256=b['data_manifest_sha256'],
                    stats_sha256=b['stats_sha256'], base_sha256=c['model']['base_sha256'],
                    source_sha256=digest(dict(package=b['source_and_asset_sha256'],
                                              amd_execution_binding_sha256=sha(binding_path))),
                    recipe_sha256=digest(c['training']), tokenizer_sha256=sha(root / 'TOKENIZER_FILES.json'),
                    config_sha256=sha(root / 'base/config.json'))
    runroot = root / 'science_run'
    runroot.mkdir(exist_ok=True)
    with writer(runroot, identity):
        if (runroot / 'OPENED.json').exists():
            raise FileExistsError('Opened formal run; no compute replay/resume')
        boundary.before_phase()
        data_root = (root / b['data_root']).resolve()
        data_root.relative_to(root)
        data = admitted_data(data_root, b['data_manifest_sha256'])
        if digest(data.stats) != b['stats_sha256']:
            raise ValueError('Original statistics differ')
        storage = ModelScopeStorage(root)
        if type(storage) is not ModelScopeStorage:
            raise TypeError('Actual ModelScope durable storage only')
        provider = Provider(storage)
        proofs = Proofs(runroot, identity, provider)
        write(runroot / 'OPENED.json', dict(identity=identity, provider=storage.provider.provider,
                                            session_id=b['session_id'], execution_grant_sha256=b['execution_grant']['sha256']))
        world = None
        base = {}
        phase = 'PROBE'
        try:
            probe = runroot / 'PROBE.json'
            write(probe, dict(identity=identity))
            proofs.publish(probe, 'storage_probe')
            phase = 'QUALIFICATION'
            boundary.before_phase()

            def factory():
                base.update(prepare_base(root, data, qb))
                write(runroot / 'qualification' / 'STRICT_LOADING.json', base['loading'])
                return Server(base['model'], data.stats, base['processor'].tokenizer, 'cuda')

            native = read(root / 'BACKEND_BINDING.json')
            world, server, ledger = integrated_qualification(root, runroot / 'qualification',
                                                             read(root / 'OBSERVATION_CONTRACT.json'), native,
                                                             identity, boundary.deadline(), factory,
                                                             amd_binding=read(b['amd_native_binding']['path']))
            boundary.follow_credentials(ledger)
            qual = runroot / 'qualification'
            actual_native = read(qual / 'RESULT.json')
            if actual_native['status'] != 'AMD_QUALIFICATION_COMPLETE_NOT_SCIENCE':
                raise ValueError('Actual AMD native qualification not complete')
            proofs.seal('qualification', [p for p in qual.rglob('*') if p.is_file() and p.name != 'EVALUATION_LEDGER.json'],
                        dict(status=actual_native['status']))
            roots = c['evaluation']['development_roots_proposed']
            bounds = (native['action_policy']['low'], native['action_policy']['high'])
            phase = 'BASE12'
            endpoint(proofs, 'official_Base_common_stats', world, server, identity, roots, bounds, boundary)
            base_ready(proofs, roots, identity)
            phase = 'TRAIN250'
            boundary.before_phase()
            if {n: tensor_sha(p) for n, p in base['model'].named_parameters() if p.requires_grad} != base['official_trainable_hashes']:
                raise ValueError('Official Base mutated before formal adaptation')
            seed_training()
            backend = Pi0Backend(base['model'], base['processor'], identity, base['loading'])
            checkpoints = Checkpoints(runroot / 'checkpoints', identity, REAL, provider)
            result = train(runroot / 'training', backend, data, checkpoints, stop_requested=boundary.stop_requested)
            checkpoint = checkpoints.check(result['checkpoint_receipt'])[0]
            if checkpoint['step'] != result['step']:
                raise ValueError('Checkpoint step differs')
            files = [runroot / 'training' / 'RESULT.json', Path(result['checkpoint_receipt'])]
            if (runroot / 'training' / 'CALLS.jsonl').exists():
                files.append(runroot / 'training' / 'CALLS.jsonl')
            proofs.seal('training', files, result)
            saved = proofs.load_phase('training')
            if after_training(saved) == 'PAUSED_NO_CANDIDATE':
                world.close()
                world = None
                return terminal(proofs, dict(status='PAUSED_NO_CANDIDATE', identity=identity, training=saved,
                                             cross_vm_compute_resume='NOT_QUALIFIED'))
            phase = 'CANDIDATE12'
            boundary.before_phase()
            rows = base_ready(proofs, roots, identity)
            paired = {(r['root'], r['condition']): r['initial_fingerprint'] for r in rows}
            endpoint(proofs, 'adapted_final250_common_stats', world, server, identity, roots, bounds, boundary, paired)
            proofs.load_phase('adapted_final250_common_stats')
            world.close()
            world = None
            return terminal(proofs, dict(status='SCIENCE_PHASES_DURABLE_PENDING_FINAL_HOST_CLOSEOUT', identity=identity,
                                         formal_optimizer_updates=250, registered_scientific_episodes=24,
                                         runtime_release='ROOT_EXACT_MODELSCOPE_CLOSEOUT_REQUIRED'))
        except BaseException as error:
            write(runroot / 'FAILED.json', dict(status='STOPPED_PRESERVE_PHASE_NO_REPLAY', phase=phase,
                                                identity=identity, error_type=type(error).__name__,
                                                cross_vm_compute_resume='NOT_QUALIFIED'))
            raise
        finally:
            if world is not None:
                world.close()
