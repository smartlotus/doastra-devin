"""No-copy inspection of the explicitly indexed historical student parent.

Not an admission producer; never calls the frozen incremental process/ledger.
"""
import argparse
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import tarfile

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / 'reports/b2_kaggle_20261026/student_parent049'
PREDECESSOR = '.runtime/b1_remaining_20261024/integration003/package/evidence/predecessor/'
MODELS = 'reports/b1_remaining_kaggle_20261025/paired_evaluation001/native_model_inputs001/MODEL_INPUTS.json'
REGISTRY = '.runtime/b1_remaining_kaggle_20261025/original_inputs001/EVALUATION_REGISTRATION.json'
CORE = 'reports/branch2_parent_r2/incremental.py'
CONTRACT = 'reports/branch2_parent_r2/PARENT_CONTRACT.json'
ARCHIVE_SHA = 'ed807630ce127e3dcfcb5e04697d4cfb124db4fba23084ebb1f9c888d4140f7c'


def sha(data):
    return hashlib.sha256(data).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def inspect():
    import numpy as np  # No model or simulator dependencies.
    sources = {}
    def small(name):
        path = ROOT / name
        require(path.stat().st_size < 2 * 1024**2, 'Small metadata only')
        raw = path.read_bytes()
        sources[name] = dict(bytes=len(raw), sha256=sha(raw))
        return json.loads(raw)
    models = small(MODELS)['models']
    registration = small(REGISTRY)
    contract = small(CONTRACT)
    acceptance = small(PREDECESSOR + 'FINAL_ACCEPTANCE_RECOVERED.json')
    delivery = acceptance['final']['student_delivery']
    require(delivery['status'] == 'STUDENT_EVIDENCE_PROVIDER_VERIFIED', 'Original delivery not verified')
    require(delivery['provider']['sha256'] == ARCHIVE_SHA, 'Unexpected original archive binding')
    require(sha((ROOT / CORE).read_bytes()) == contract['processor_sha256'], 'Frozen predicates changed')
    spec = importlib.util.spec_from_file_location('frozen_b2_incremental', ROOT / CORE)
    core = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(core)
    inventory = []
    for model_id, item in models.items():
        package = ROOT / item['package']
        package.resolve().relative_to(ROOT)
        manifest = small((package / 'manifest.json').relative_to(ROOT).as_posix())
        require(sources[(package / 'manifest.json').relative_to(ROOT).as_posix()]['sha256'] ==
                item['expected']['manifest_sha256'], 'Model manifest changed')
        receipt_name = Path(item['acceptance']).as_posix()
        small(receipt_name)
        require(sources[receipt_name]['sha256'] == item['acceptance_sha256'], 'Model acceptance changed')
        weight = next(a for a in manifest['assets'] if a['relative_path'] == 'model.safetensors')
        require(weight['sha256'] == item['expected']['model_sha256'], 'Model identity differs')
        require(manifest['source_checkpoint_sha256'] == item['checkpoint_sha256'], 'Checkpoint lineage differs')
        require((package / 'model.safetensors').stat().st_size == weight['size_bytes'], 'Weight size differs')
        inventory.append(dict(model_id=model_id, package=package.relative_to(ROOT).as_posix(),
                              checkpoint_sha256=item['checkpoint_sha256'], model_sha256=weight['sha256'],
                              local_weight_bytes=weight['size_bytes'], weight_rehashed=False,
                              original_acceptance=receipt_name))
    archive = ROOT / (PREDECESSOR + 'STUDENT_RESULT.tar')
    require(archive.stat().st_size == delivery['provider']['bytes'], 'Archive size differs')
    names = ['NATIVE_CONTRACT.json', 'STUDENT_BINDING.json', 'native/episode.json',
             'native/COMMITTED.json', 'native/INITIAL_STATE.json', 'native/WORKER_RESULT.json']
    members = {}
    with tarfile.open(archive, 'r:') as tar:
        counts = {}
        for m in tar:
            if m.name in names + ['native/trace.npz']:
                require(m.isfile(), 'Non-regular source member')
                counts[m.name] = counts.get(m.name, 0) + 1
        require(set(counts) == set(names + ['native/trace.npz']) and all(v == 1 for v in counts.values()),
                'Missing or duplicate source members')
        for name in names:
            require(tar.getmember(name).size < 1024**2, 'Metadata member too large')
            raw = tar.extractfile(name).read()
            members[name] = dict(bytes=len(raw), sha256=sha(raw), value=json.loads(raw))
        require(tar.getmember('native/trace.npz').size < 10 * 1024**2, 'Trace bound exceeded')
        raw = tar.extractfile('native/trace.npz').read()
    episode = members['native/episode.json']['value']
    commit = members['native/COMMITTED.json']['value']
    native = members['NATIVE_CONTRACT.json']['value']
    binding = members['STUDENT_BINDING.json']['value']
    require(commit['episode_sha256'] == members['native/episode.json']['sha256'], 'Original receipt commit differs')
    require(commit['trace_sha256'] == episode['trace_sha256'] == sha(raw), 'Original trace commit differs')
    require(episode == delivery['episode'], 'Provider-accepted episode differs')
    require(episode['contract_sha256'] == members['NATIVE_CONTRACT.json']['sha256'], 'Native contract binding differs')
    require(native['task_spec'] == contract['task_spec'], 'Task semantics differ')
    model_id = binding['model']['item']['id']
    require(model_id == 'dose30_seed886101', 'Unexpected historical model')
    require(episode['model_sha256'] == models[model_id]['expected']['model_sha256'] and
            episode['checkpoint_sha256'] == models[model_id]['checkpoint_sha256'], 'Student model lineage differs')
    require(episode['root'] == native['root'] == 941001 and episode['split'] == 'development' and
            941001 in registration['development_roots'] and 941001 not in registration['confirmation_roots'],
            'Original root/split differs')
    n = episode['accepted_controls']
    with np.load(io.BytesIO(raw), allow_pickle=False) as z:
        require(all(k in z.files for k in (*core.FIELDS, 'time')), 'Missing required Truth fields')
        arrays = {k: z[k].tolist() for k in (*core.FIELDS, 'time')}
        shape = {k: list(z[k].shape) for k in (*core.FIELDS, 'time', 'action', 'observation.state')}
        require(z['action'].shape == (n, 4) and z['observation.state'].shape == (n + 1, 6), 'Action/state alignment differs')
        require(all(len(arrays[k]) == n + 1 for k in arrays), 'Truth is not full N+1')
    result = core.predicates(arrays, n, native['task_spec'])
    time_values = arrays['time']
    required = ('parent_run', 'parent_episode', 'parent_trace_sha256', 'task_spec_hash',
                'observation_contract_hash', 'dose', 'optimizer_seed', 'source_kind', 'parent_line',
                'task', 'role', 'initial_state_sha256', 'steps', 'accepted_actions', 'status', 'success')
    return dict(status='REAL_STUDENT_SOURCE_LOCATED_NOT_ADMITTED_TO_LEGACY_R2',
        scientific_admission=False, new_scientific_contract=False, original_ledger_modified=False,
        source_archive=dict(path=archive.relative_to(ROOT).as_posix(), bytes=archive.stat().st_size,
            inherited_provider_sha256=ARCHIVE_SHA, archive_rehashed=False,
            acceptance=PREDECESSOR + 'FINAL_ACCEPTANCE_RECOVERED.json'),
        archive_members={k: v for k, v in members.items()},
        trace=dict(member='native/trace.npz', bytes=len(raw), sha256=commit['trace_sha256'],
                   member_sha_verified_now=True, shapes=shape, RGB_materialized=False),
        six_models=inventory, sources=sources, processor=dict(path=CORE, sha256=contract['processor_sha256']),
        original_episode=episode, original_binding=binding['model']['item'],
        original_time=dict(first=time_values[0], last=time_values[-1],
            max_elapsed_grid_error=max(abs((v-time_values[0])-i/10) for i, v in enumerate(time_values)),
            modified=False), legacy_predicates_on_original_time=result,
        missing_legacy_receipt_fields=[k for k in required if k not in episode],
        blockers=['Native archive/receipt ABI is not legacy DELIVERY/sealed-batch SOURCE_MAPPING ABI.',
            'No fresh-campaign owner mapping/admission to old B1_R2_DOSE4X_COLAB_PLAN_20261020 contract.',
            'Original simulation time begins at 0.5 seconds; frozen predicates require i/10 within 1e-12. No time rewrite applied.',
            'No other five final-model native student episodes established by the indexed lineage; 009 is TECHNICAL_UNKNOWN without receipt.'],
        reuse='Existing intake_20261021/receive.py and incremental.py retained; no second admission engine.',
        training=0, simulation=0, provider=0, payload_copies=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    target = args.output.resolve()
    target.relative_to(OUT.resolve())
    require(not target.exists(), 'Refuse overwrite')
    result = inspect()
    data = json.dumps(result, indent=2, ensure_ascii=False).encode('utf8')
    require(len(data) < 1024**2, 'Small receipt only')
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open('xb') as stream:
        stream.write(data)
    print(json.dumps(dict(status=result['status'], predicate_status=result['legacy_predicates_on_original_time'],
                          output=str(target), bytes=len(data))))


if __name__ == '__main__':
    main()
