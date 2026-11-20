"""Prepare an A04 native qualification or the gated finite paired-learning run."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import operate_a02_native_runtime as runtime
from a02_cloud_native import write_json
from freeze_a03_matrix import canonical, source_modules as matrix_modules


MODE = os.environ.get('AB_A_PAIR_MODE', 'qualification')
if MODE not in ('qualification', 'fit'):
    raise ValueError('Choose the explicit A04 qualification or fit mode')
SUFFIX = '001' if MODE == 'qualification' else '002'
RUN_ID = f'ab_a_a04_pair_20261111_{SUFFIX}'
REF = f'lotus30/doastra-ab-a-pair-20261111-{SUFFIX}'
FOLDER = runtime.ROOT/RUN_ID
OFFSETS = dict(home=[0., 0.], target_x_m020=[-.02, 0.], target_x_p020=[.02, 0.],
               target_y_m020=[0., -.02], target_y_p020=[0., .02])


def model_sources():
    modules = matrix_modules()
    local = Path(__file__).parent
    for name in ('a04_pair_data.py', 'a04_native_pairs.py', 'a04_gate_training.py'):
        modules['ab_a/'+name] = (local/name).read_bytes()
    modules['a04_cloud.py'] = (local/'a04_cloud.py').read_bytes()
    for name, body in modules.items():
        if name.endswith('.py'):
            compile(body, name, 'exec')
    return modules


def training_roots():
    manifest = runtime.read(runtime.TASK/'reports/ab_a/A03/PACE_TRAIN_INPUTS_001.json')
    split_path = runtime.PROJECT/manifest['split_path']
    if hashlib.sha256(split_path.read_bytes()).hexdigest() != manifest['split_sha256']:
        raise ValueError('The original FTE training split changed')
    original = runtime.read(split_path)['train']
    allowed = {(row['condition'], row['reset_seed'], row['episode_id']) for row in original}
    groups = {condition: [] for condition in OFFSETS}
    for row in manifest['episodes']:
        if row['split'] != 'train' or (row['condition'], row['reset_seed'], row['episode_id']) not in allowed:
            raise ValueError('A04 root is outside the frozen base-policy training split')
        groups[row['condition']].append(row)
    selected = []
    for offset in range(max(map(len, groups.values()))):
        for group in groups.values():
            if offset < len(group):
                selected.append(group[offset])
    selected = selected[:16]
    if len({row['reset_seed'] for row in selected}) != 16:
        raise ValueError('A04 requires16 unique training roots')
    roots = [dict(root_id=f'a04-train-{index+1:02}', reset_seed=row['reset_seed'],
        condition=row['condition'], target_offset_xy_m=OFFSETS[row['condition']],
        head=6101+index%2, policy_seed=19600100+index, train_episode_id=row['episode_id'])
        for index, row in enumerate(selected)]
    return roots, manifest['split_sha256']


def scientific_admission():
    """The coordinator records the existing A03 decision against full evidence."""
    path = runtime.TASK/'reports/ab_a/A03/A04_ADMISSION.json'
    decision = runtime.read(path)
    contract = runtime.read(runtime.ROOT/'ab_a_a03_mechanism_20261111/CONTRACT.json')
    if decision['status'] != 'A04_ADMITTED' or decision['contract_id'] != contract['contract_id']:
        raise ValueError('A04 needs the complete A03 scientific decision')
    if not decision['evidence']:
        raise ValueError('A04 admission must reference its reviewed evidence')
    for row in decision['evidence']:
        source = runtime.TASK/row['path']
        if hashlib.sha256(source.read_bytes()).hexdigest() != row['sha256']:
            raise ValueError('A04 admission evidence changed')
    for shard in range(1, 5):
        accepted = runtime.read(runtime.ROOT/f'ab_a_a03_mechanism_20261111_{shard:03}/ci_publisher/ACCEPTANCE.json')
        if (accepted['status'] != 'A03_MECHANISM_SHARD_COMPUTED'
                or accepted['archive']['provider_readback'] != 'FULL_BYTE_SHA256_PASS'
                or accepted['result']['contract_id'] != contract['contract_id']):
            raise ValueError('Accept the complete A03 matrix before paired collection')
    qualification = runtime.read(runtime.ROOT/'ab_a_a04_pair_20261111_001/ci_publisher/ACCEPTANCE.json')
    if (qualification['status'] != 'A04_NATIVE_RESTORE_PASS_ENGINEERING_ONLY'
            or qualification['archive']['provider_readback'] != 'FULL_BYTE_SHA256_PASS'):
        raise ValueError('A04 exact NVIDIA restore qualification needs full Drive acceptance')
    return decision


def remaining_stage_budget(qualification):
    """Reserve the entire immutable qualification cap, even if it finishes early."""
    if (qualification['run_id'] != 'ab_a_a04_pair_20261111_001'
            or qualification['mode'] != 'RESTORE_QUALIFICATION'):
        raise ValueError('A04 needs the exact prior qualification budget')
    original = dict(active_seconds=14400, controls=80000, capture_controls=16000,
                    branch_controls=64000, active_queries=16000)
    reserved = {key: qualification['active_seconds'] if key == 'active_seconds'
                else qualification['limits'][key] for key in original}
    if any(type(value) is not int or not 0 <= value < original[key] for key, value in reserved.items()):
        raise ValueError('Qualification leaves no valid original A04 budget')
    return dict(original=original, reserved_qualification=reserved,
        qualification_binding=qualification['binding'],
        remaining={key: original[key]-reserved[key] for key in original},
        reclaim_unused_qualification_budget=False)


def prepare():
    if FOLDER.exists():
        raise FileExistsError('Reconcile the existing A04 run')
    baseline = runtime.read(runtime.ROOT/'ab_a_a03_baseline_20261111_004/ci_publisher/ACCEPTANCE.json')
    previous = runtime.read(runtime.ROOT/'ab_a_a03_baseline_20261111_004/FREEZE.json')['spec']
    if (baseline['status'] != 'A03_BASELINE_QUALIFICATION_PASS_ENGINEERING_ONLY'
            or baseline['archive']['provider_readback'] != 'FULL_BYTE_SHA256_PASS'):
        raise ValueError('Accepted GPU six-arm baseline is required')
    keys = ('runtime', 'input_archive', 'heads_manifest', 'processor_pins', 'head_pins',
            'render_settings', 'device', 'render_vendor')
    spec = {key: previous[key] for key in keys}
    roots, split_sha = training_roots()
    admission = None
    stage_budget = None
    if MODE == 'qualification':
        roots = roots[:1]
        cuts = (1, 7)
        controls, capture, branches, queries = 25, 7, 18, 8
        active_seconds, restores, updates = 1800, 2, 0
    else:
        admission = scientific_admission()
        # Cover an old plan with five legal lanes and one with its final lane.
        cuts = (7, 65)
        qualification = runtime.read(runtime.ROOT/'ab_a_a04_pair_20261111_001/FREEZE.json')['spec']
        stage_budget = remaining_stage_budget(qualification)
        remaining = stage_budget['remaining']
        controls, capture, branches, queries = (remaining[key] for key in
            ('controls', 'capture_controls', 'branch_controls', 'active_queries'))
        active_seconds, restores, updates = remaining['active_seconds'], 64, 2000
        allocated_seconds = int(os.environ.get('AB_A_PAIR_ACTIVE_SECONDS', active_seconds))
        if not 600 <= allocated_seconds <= active_seconds:
            raise ValueError('Formal A04 runtime allocation exceeds the remaining original stage budget')
        stage_budget['allocated_active_seconds'] = allocated_seconds
        stage_budget['unallocated_active_seconds'] = active_seconds-allocated_seconds
        active_seconds = allocated_seconds
    slots = []
    for root in roots:
        for control in cuts:
            slots.append(dict(cut_id=f"{root['root_id']}-t{control:03}", root_id=root['root_id'],
                order=len(slots), control=control, head=root['head'], source_id=f"fte{root['head']}"))
    spec.update(schema='ab-a-a04-pair-v1', run_id=RUN_ID,
        mode='RESTORE_QUALIFICATION' if MODE == 'qualification' else 'PAIR_COLLECTION_AND_FIT',
        roots=roots, slots=slots, source_hashes={str(head): previous['head_pins'][f'head_{head}.safetensors']['sha256']
            for head in (6101, 6102)}, train_split_sha256=split_sha, a03_admission=admission,
        qualification_controls=9, active_seconds=active_seconds, min_free_bytes=12*1024**3,
        evidence_cap_bytes=512*1024**2, action_bounds_m=[[.075, -.17], [.39, .17]],
        limits=dict(initial_controls=0, controls=controls, new_controls=controls,
            capture_controls=capture, branch_controls=branches, physics_steps=50*controls,
            resets=len(roots), restores=restores, renders=controls+len(roots)+restores,
            active_queries=queries, shadow_queries=0, optimizer_updates=updates),
        authorization='USER_STANDING_EXPERIMENT_AUTHORIZATION_20261016', automatic_replay=False)
    if MODE == 'fit':
        spec['stage_budget'] = stage_budget
        validation_roots = [roots[index]['root_id'] for index in (2, 5, 10, 13)]
        spec['training'] = dict(seeds=[1961, 1962], updates_per_seed=1000, batch_size=64,
            hidden_width=32, learning_rate=.001, optimizer='Adam', loss='paired_success_difference_MSE',
            fit_roots=[root['root_id'] for root in roots if root['root_id'] not in validation_roots],
            validation_roots=validation_roots)
        spec['signal_assessment'] = dict(
            scope='Engineering fit completion alone does not admit A05',
            minimum_nonzero_fit_labels=1, minimum_nonzero_validation_labels=1,
            both_seed_validation_mse_strictly_below_zero_predictor=True,
            maximum_validation_action_disagreement_fraction=.25,
            threshold_grid=[round(-1+.1*index, 1) for index in range(21)],
            threshold_objective='mean_validation_paired_gain_replace_vs_continue_across_seeds',
            threshold_tie_break='largest_threshold',
            require_both_seed_validation_gain_positive=True,
            unstable_or_ties_disposition='INCONCLUSIVE_NO_OUTCOME_DRIVEN_SUPPLEMENT')
    modules = model_sources()
    spec['modules'] = {name: hashlib.sha256(body).hexdigest() for name, body in modules.items()}
    spec['binding'] = canonical(spec)
    cell = ('from pathlib import Path\nimport sys,tempfile\n'
        "with tempfile.TemporaryDirectory(prefix='ab-a-pair-src-') as directory:\n"
        '    root=Path(directory)\n'
        f'    modules={modules!r}\n'
        '    for name,body in modules.items():\n'
        '        path=root/name\n        path.parent.mkdir(parents=True,exist_ok=True)\n        path.write_bytes(body)\n'
        '    sys.path.insert(0,directory)\n    from a04_cloud import cloud_job\n'
        f'    cloud_job({spec!r},root)\n')
    compile(cell, REF, 'exec')
    notebook = dict(nbformat=4, nbformat_minor=5, metadata={'kernelspec': dict(name='python3', language='python', display_name='Python 3')},
        cells=[dict(cell_type='code', id='paired-run', source=cell.splitlines(True), metadata={}, execution_count=None, outputs=[])])
    FOLDER.mkdir()
    write_json(FOLDER/'notebook.ipynb', notebook)
    frozen = dict(status='A04_FROZEN_NOT_SUBMITTED', ref=REF, spec=spec,
        notebook=runtime.original.proof(FOLDER/'notebook.ipynb'), enable_gpu=True, enable_internet=True,
        dataset_sources=runtime.SOURCES+['lotus30/doastra-ab-a-fte-heads-20261110-001/1'],
        kernel_sources=['lotus30/doastra-ab-a-fte-parity-20261110-001/1'], automatic_replay=False)
    write_json(FOLDER/'FREEZE.json', frozen)
    return frozen


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    frozen = prepare()
    print(json.dumps(dict(run_id=RUN_ID, mode=frozen['spec']['mode'], binding=frozen['spec']['binding'],
                         notebook=frozen['notebook'], slots=len(frozen['spec']['slots']))))
