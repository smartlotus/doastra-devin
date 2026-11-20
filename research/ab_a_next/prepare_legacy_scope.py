"""Read-only, finite legacy reset scope for conservative CPU projection.

No source module is executed. Later frozen contracts support possible reset
geometry; they do not reconstruct the original execution environment.
"""
import hashlib
import json
from pathlib import Path

TASK = Path(__file__).resolve().parents[2]
PROJECT = TASK.parents[1]
CONTEXT = dict(env_sha256='142a110df4dc6f30428bbe696123ead50c1c5cc2f60cfe4a4781dd9bc21a9284',
    scene_sha256='bc51a5c52f53c5544fa700af6bb14244e98c5b7596c8dbd70cba981ae5dda77a',
    library_sha256='23841520ecf60ad648405674a757f260949f7cf6b44deb284398b9851b3f061d',
    numpy_version='2.2.6', mujoco_version='3.3.7', condition='home')
ROLE = 'SOURCE_SUPPORTED_CONSERVATIVE_VIRTUAL'
FRESH = 'plans/20261013_local_policy_edit_fresh/CONTRACT.json'
G1 = 'plans/20261013_g1_fte_reference/CONTRACT.json'
CHUNK = 'plans/20261013_chunk_mixture/CONTRACT.json'
RESERVATIONS = 'reports/ab_a_next/input_preparation/ROOT_FAMILY_RESERVATIONS_010.json'
AUDIT = 'reports/ab_a_next/input_preparation/ROOT_EXCLUSION_SOURCE_AUDIT_001.json'
PROTOCOLS = (
    'reports/deployment_direction_20261002/rev_002/P_EVAL_V2.json',
    'reports/deployment_direction_20261002/rev_004/G04_FEWSTEP_V1.json',
    'reports/deployment_direction_20261003/G05_PROTOCOL.json',
    'reports/deployment_direction_20261004/G05R_PROTOCOL.json')
PINS = {
    FRESH: '0c53db72da2014826da794a5322d1f18ab81f37daa55491226ac44205a23c2d9',
    G1: 'fb6108013519659ca3c646334bea2696fb0d829ddc39b9ad1b9268b81d3ad217',
    CHUNK: '999e9dd79def3784442b14969b2568b6075dd1e0eed7b482083829c1b8a9b17f',
    PROTOCOLS[0]: '2d8f1d9758e403f4cde9cb6f0d9601b88235495df2a77cf0a042922cd12a5ff8',
    PROTOCOLS[1]: '2f66335869c931d066b7d073d28d3210fcee26f6442fffe5c21987842ccb08f0',
    PROTOCOLS[2]: '8322ac1a2654a8feff5990233e9d78ff8e3f9491c86211e02451a3b696dd0ca5',
    PROTOCOLS[3]: '25b795f48c06010e24b37746d7b8e1f1bb1570eb86e076c21ab0756145b0499c',
    'research/deployment_efficiency/g04_runner.py': '686b3672f71e417dec674dfc20dc948f1ecb8c675cb8a262ccc31da95dda5ae1',
}
PRODUCERS = ('src/spatial/backend.py', 'src/spatial/core.py',
    'research/skill_recovery/common.py', 'research/skill_recovery/rollout.py',
    'research/deployment_efficiency/g03_runner.py',
    'research/deployment_efficiency/g04_runner.py',
    'research/deployment_efficiency/g05_eval.py',
    'research/deployment_efficiency/g05_rollout.py',
    'research/local_policy_edit_fresh/runner.py',
    'research/chunk_mixture/runner.py', 'research/chunk_mixture/config.py',
    'research/g1_fte_reference/config.py')
NEW_RANGES = [[20261033, 20261100], [20261130, 20261200],
              [20261228, 20261300], [20270132, 20270301]]


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def require(value, message):
    if not value:
        raise ValueError(message)


def ranges(values):
    result = []
    for value in sorted(set(values)):
        if result and value == result[-1][1] + 1:
            result[-1][1] = value
        else:
            result.append([value, value])
    return result


def seed_set(rows):
    return {n for low, high in rows for n in range(low, high + 1)}


def build(project=None, task=None):
    """Return (scope, relative-path -> original bytes), without disk writes."""
    project, task = Path(project or PROJECT), Path(task or TASK)
    files = {}

    def read(path, expected, root=project):
        raw = (root / path).read_bytes()
        require(sha(raw) == expected, 'Source byte identity differs: ' + path)
        files[path] = raw
        return raw

    docs = {path: json.loads(read(path, expected)) for path, expected in PINS.items()
            if path.endswith('.json')}
    fresh, g1, chunk = docs[FRESH], docs[G1], docs[CHUNK]
    edges = []
    for path, doc in ((FRESH, fresh), (G1, g1), (CHUNK, chunk)):
        for suffix, expected in (('env_gym_ee.py', CONTEXT['env_sha256']),
                                 ('human_env.xml', CONTEXT['scene_sha256'])):
            matches = [(key, value) for key, value in doc['inputs'].items() if key.endswith(suffix)]
            require(len(matches) == 1 and matches[0][1] == expected, 'Environment/scene pointer differs')
            edges.append(dict(source=path, selector='$.inputs[' + json.dumps(matches[0][0]) + ']', sha256=expected))
    require(g1['inputs'][str(project / CHUNK)] == PINS[CHUNK], 'G1 inherited contract edge differs')
    require(fresh['reset_base'] == 20310001 and fresh['reset_probe_span'] == 500,
            'Fresh registered pool differs')
    expected_sources = dict(fresh['sources'])
    expected_sources.update(chunk['sources'])
    expected_sources.update(g1['sources'])
    expected_sources.update(docs[PROTOCOLS[3]]['source_closure'])
    for path in PRODUCERS:
        expected = PINS.get(path, expected_sources.get(path))
        require(expected is not None, 'Unbound producer: ' + path)
        read(path, expected)
        edges.append(dict(source=(PROTOCOLS[3] if path in docs[PROTOCOLS[3]]['source_closure'] else
                                  G1 if path in g1['sources'] else FRESH),
                          selector=('$.source_closure' if path in docs[PROTOCOLS[3]]['source_closure'] else '$.sources')
                                   + '[' + json.dumps(path) + ']', sha256=expected,
                          binding=('current_explicit_source_witness' if path in PINS else 'frozen_source')))
    # G04 runner is an explicit current witness, not present in old closures.
    edges = [e for e in edges if e.get('binding') != 'current_explicit_source_witness']
    edges.append(dict(source='research/deployment_efficiency/g04_runner.py',
                      selector='cmd_prefix', binding='current_explicit_source_witness',
                      sha256=PINS['research/deployment_efficiency/g04_runner.py']))
    reservation = json.loads(read(RESERVATIONS,
        '39f935dc41835e0b8130428683cf9901b07b0f01c7bef5189ecbb05e9fba5eb5', task))
    audit = json.loads(read(AUDIT,
        '3583f5a7f954a08c7703fe0a016e7fb1d07f7e1196db10a03017a308f881d0e4', task))
    # Only the enumerated reset metadata families; never recursively collect
    # numbers, checkpoint pointers, RNG seeds or other contract parameters.
    metadata = []
    for row in audit['sources']:
        if row['source_index'] not in ([16, 17, 18, 20, 21] + list(range(25, 33)) + [35, 37, 38, 39, 40]):
            continue
        path = Path(row['path']).relative_to(project).as_posix()
        binding = next((name for name, doc in ((FRESH, fresh), (G1, g1), (CHUNK, chunk))
                        if doc['inputs'].get(str(project / path)) == row['sha256']), None)
        require(binding is not None, 'Oct13 metadata edge differs: ' + path)
        read(path, row['sha256'])
        metadata.append(path)
        edges.append(dict(source=binding, selector='$.inputs[' + json.dumps(str(project / path)) + ']',
                          target=path, sha256=row['sha256']))
    require(len(metadata) == 18, 'Finite legacy metadata set differs')
    bounds = [('G03', 20261002, 20261202), ('G04', 20261101, 20261301),
              ('G05', 20261201, 20261401), ('G05R', 20270101, 20270301),
              ('default_development', 20261301, 20261501),
              ('local_policy_edit_fresh', 20310001, 20310501), ('G1', 20320001, 20320501)]
    for doc, base in zip((docs[p] for p in PROTOCOLS), (20261002, 20261101, 20261201, 20270101)):
        declared = doc.get('seed_policy', {}).get('env_reset_base')
        if declared is None:
            declared = doc['evaluation']['reset_window']['env_reset_base']
        require(declared == base, 'Old G registered base differs')
    pools = [dict(label=label, low=low, high=high, condition='home',
                  source_ids=[FRESH, G1, CHUNK, *PROTOCOLS, *PRODUCERS, *metadata],
                  projection_role=ROLE, actual_exposure_count_inferred=False)
             for label, low, high in bounds]
    old = seed_set(reservation['candidate_blocked_seed_ranges'])
    new = seed_set([[lo, hi] for _, lo, hi in bounds]) - old
    require(len(old) == 9038 and len(new) == 382 and ranges(new) == NEW_RANGES,
            'Conservative numeric union differs')
    shifted = [dict(id='joint_' + axis + '_' + sign + '020', kind='joint',
                    delta=([value, 0.0] if axis == 'x' else [0.0, value]))
               for axis in ('x', 'y') for sign, value in (('m', -.02), ('p', .02))]
    scope = dict(schema='ab-a-next-legacy-scope-v1', status=ROLE, context=dict(CONTEXT),
        pools=pools, shifted_conditions=shifted, shifted_pool_labels=['G03', 'G04', 'G05', 'G05R'],
        numeric_seed_ranges=ranges(old | new), numeric_seed_count=9420,
        new_numeric_seed_count=382, new_numeric_seed_ranges=ranges(new), source_edges=edges,
        boundary_semantics='Attempt current seed, increment, then reject seed > base+span; inclusive endpoint',
        original_execution_context_fully_reconstructed=False, inputs_pinned=False,
        allphysicalcomplete=False, coverage_complete=False, new_root_ids_selected=False,
        formal_execution=False, outcome_selection=False, provider_calls=0, native_calls=0, model_loads=0,
        limitations=[
            'Source-supported conservative virtual projections, not actual historical execution denominators.',
            'Oct13 binds old metadata with later env/scene/source identities; earliest actual execution context remains unresolved.',
            'Original FTE rollout e2e3538b/common f57657fa identities were not recovered; current sources are conservative witnesses.',
            'Current G05 evaluator is the G05R revision; original G05 evaluator 879d2d27 is not asserted as current or executed.',
            'G04 runner is an explicitly pinned current witness, not an original protocol-closure claim.',
            'Original lerobot environment path is unavailable locally; env/scene pointers are contract hashes only.',
            'Only enumerated finite reset families are projected; non-reset numeric parameters are not promoted.',
            'Global unregistered exposure and teacher pretraining exposure remain UNKNOWN.'])
    scope['source_manifest'] = [dict(path=path, bytes=len(raw), sha256=sha(raw)) for path, raw in sorted(files.items())]
    files['LEGACY_SCOPE.json'] = canonical(scope)
    return scope, files
