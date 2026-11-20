"""Verify and install a flat exact ACT native history over the legacy prefix."""
import hashlib
import json
from collections.abc import Mapping
from pathlib import Path, PurePosixPath
import re
import tarfile
import tempfile

from session_policy import policy_for_history_admission

import frontier_legacy025 as legacy
from history_pack import check_ref, inside, inventory, revision_name


SCHEMA = 'ACT_NATIVE_FLAT_FRONTIER_V1'
UNKNOWN = ['2036103200/home/24_7101', '2036103204/home/24_7101']
COUNTERS = {'controls': 'control_entered', 'physics_steps': 'physics_reserved',
            'neural_queries': 'query_entered'}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def proof(ref):
    return {key: ref[key] for key in ('bytes', 'sha256')}


def read_range(stream, offset, ref):
    stream.seek(offset)
    raw = stream.read(ref['bytes'])
    require(len(raw) == ref['bytes'] and legacy.sha(raw) == ref['sha256'],
            'Native archive member bytes differ')
    return raw


class EpisodeFiles(Mapping):
    """Keep offsets rather than historical trace bytes in process memory."""
    def __init__(self, path, ranges):
        self.path = path
        self.ranges = ranges

    def __iter__(self):
        return iter(self.ranges)

    def __len__(self):
        return len(self.ranges)

    def __getitem__(self, name):
        offset, ref = self.ranges[name]
        with self.path.open('rb') as stream:
            return read_range(stream, offset, ref)


def archive_index(stream, ref):
    require(hashlib.file_digest(stream, 'sha256').hexdigest() == ref['sha256']
            and stream.tell() == ref['bytes'], 'Native terminal archive bytes differ')
    stream.seek(0)
    result = {}
    with tarfile.open(fileobj=stream, mode='r:') as archive:
        for member in archive:
            path = PurePosixPath(member.name)
            require(member.isfile() and not path.is_absolute() and '..' not in path.parts
                    and '\\' not in member.name and path.as_posix() == member.name
                    and member.name not in result, 'Unsafe or duplicate native archive member')
            result[member.name] = (member.offset_data, member.size)
    return result


def verify_node(base, node, contract, eligible, packet, source, previous, costs,
                inherited_commits, qualification_before, previous_acceptance):
    import native

    revision = revision_name(node['revision'])
    acceptance = json.loads(legacy.checked(base, node['acceptance']))
    scope_raw = legacy.checked(base, node['scope'])
    worker_raw = legacy.checked(base, node['worker_terminal'])
    scope, worker = json.loads(scope_raw), json.loads(worker_raw)
    expected_status = f'ROOT_ACT{"026" if revision == "029" else revision}_EXACT_TERMINAL_NATIVE_EPISODES_VERIFIED'
    identity = acceptance['identity']
    status = identity['provider_status']
    canonical_ref = f'lotus30/doastra-act-t4-fp32-native-20261104-{revision}'
    # The accepted ACT055 bytes came from the original completed legacy Save.
    adopted_055 = revision == '055' and identity == {
        'ref': canonical_ref + '-legacy', 'kernel_id': 143414536, 'version': 1,
        'provider_status': 'COMPLETE',
        'source_sha256': '4645dd8ed9fcb616741829c807f345b136f75816ac0380c6544564e611f9553e',
    }
    require(acceptance['status'] == expected_status and acceptance['remote_terminal_verified'] is True
            and acceptance['original_unknown_no_replay'] == UNKNOWN
            and acceptance['contract_sha256'] == native.digest(contract)
            and (identity['ref'] == canonical_ref or adopted_055)
            and type(identity['kernel_id']) is int and identity['kernel_id'] > 0
            and type(identity['version']) is int and identity['version'] == 1
            and re.fullmatch(r'[0-9a-f]{64}', identity['source_sha256'])
            and status in ('COMPLETE', 'ERROR', 'CANCELLED')
            and acceptance['original_provider_status'] == status,
            'Root native terminal acceptance identity differs')
    raw_files = acceptance['raw_files']
    scopes = [name for name in raw_files if name.count('/') == 1 and name.endswith('/FORMAL_SCOPE.json')]
    require(len(scopes) == 1, 'Root acceptance must name exactly one formal output')
    home = scopes[0].split('/')[0]
    for ref, name in [('scope', 'FORMAL_SCOPE.json'), ('worker_terminal', 'formal_work/WORKER_TERMINAL.json'),
                      ('terminal_archive', 'FORMAL_TERMINAL.tar')]:
        require(proof(node[ref]) == raw_files[f'{home}/{name}'], 'Root native raw member proof differs')
    require(acceptance['scope'] == proof(node['scope']), 'Root accepted scope proof differs')
    batch = scope['formal_batch']
    admission = batch['root_admission']
    policy = policy_for_history_admission(int(revision), admission)
    if int(revision) >= 46:
        require(admission.get('engineering_revision') == int(revision), 'Native engineering revision differs')
        require(scope['budget']['wall_seconds'] == policy['scope_wall_seconds'], 'Native session wall budget differs')
        expected_budget = dict(controls=len(batch['selected'])*1000,
                               physics_steps=len(batch['selected'])*50000,
                               neural_queries=len(batch['selected'])*167)
        require(batch['new_budget'] == expected_budget
                and all(scope['budget'][key] == costs[key] + value for key, value in expected_budget.items()),
                'Original per-unit science cap differs')
    selected = batch['selected']
    completed = acceptance['completed_units']
    position = len(previous)
    require(scope['source'] == source and scope['original_contract_sha256'] == native.digest(contract)
            and scope['unknown'] == UNKNOWN and scope['denominator'] == 384
            and scope['old_run_reopened'] is False and scope['confirmatory_statistics_allowed'] is False
            and batch['previous_committed'] == list(previous) and batch['prior_spent'] == costs
            and admission['source_packet_sha256'] == packet and admission['original_unknown_replay'] is False
            and admission['original_scope_reopened'] is False and admission['provider_seconds'] == policy['provider_seconds']
            and admission['frontier_acceptance_sha256'] == previous_acceptance['sha256']
            and 1 <= len(selected) <= policy['max_batch'] and admission['episodes'] == len(selected)
            and selected == eligible[position:position + len(selected)]
            and completed == selected[:len(completed)] and acceptance['next_units'] == selected[len(completed):],
            'Native terminal scope or exact eligible prefix differs')
    qualification = scope['native_persistence_revision']
    require(admission['known_qualification_query_spend'] == qualification_before
            and qualification['qualification_queries_before'] == qualification_before
            and qualification['qualification_query_cap'] == 4
            and qualification['provider_output_verified'] is False
            and acceptance['known_qualification_queries_after'] == qualification_before + 4,
            'Native terminal cumulative qualification differs')
    partition = dict(accepted=31 + position + len(completed), unknown_no_replay=2,
                     known_unexecuted=len(eligible) - position - len(completed))
    counts = worker['summary']['counts']
    commits = worker['native_local_commits']
    require(acceptance['formal_partition_after'] == partition and worker['scope_sha256'] == native.digest(scope)
            and counts['UNKNOWN_OPEN_NO_REPLAY'] == 2 and counts['NOT_RUN'] == partition['known_unexecuted']
            and sum(counts[key] for key in ('SUCCESS', 'FAILURE', 'INVALID_INITIAL')) == partition['accepted']
            and worker['denominator'] == 384 and worker['confirmatory_statistics_allowed'] is False
            and worker['status'] == acceptance['original_worker_status']
            and worker['error_type'] == acceptance['original_error_type']
            and worker.get('inherited_native_commits', []) == inherited_commits
            and commits == acceptance['native_commits'] and [record['unit'] for record in commits] == completed,
            'Native worker terminal partition or commit ledger differs')
    path = inside(base, node['terminal_archive']['path'])
    required_names = set(native.FILES) | {native.COMMIT}
    added_costs = dict.fromkeys(COUNTERS, 0)
    with path.open('rb') as stream:
        archive = archive_index(stream, node['terminal_archive'])
        for name, raw in [('FORMAL_SCOPE.json', scope_raw), ('work/WORKER_TERMINAL.json', worker_raw)]:
            offset, size = archive[name]
            stream.seek(offset)
            require(size == len(raw) and stream.read(size) == raw, 'Native terminal archive metadata differs')
        episode_prefix = 'work/evaluation/episodes/'
        episode_members = {name for name in archive if name.startswith(episode_prefix)}
        expected_members = {f'{episode_prefix}{native.digest(unit)}/{name}'
                            for unit in completed for name in required_names}
        require(episode_members == expected_members, 'Unexpected or missing native episode archive member')
        with tempfile.TemporaryDirectory(prefix='act-node-', dir=base) as temporary:
            folder = Path(temporary)
            for unit, commit in zip(completed, commits, strict=True):
                digest = native.digest(unit)
                ranges = {}
                for name in sorted(required_names):
                    offset, size = archive[f'{episode_prefix}{digest}/{name}']
                    ref = raw_files[f'{home}/formal_work/evaluation/episodes/{digest}/{name}']
                    require(size == ref['bytes'], 'Native episode member size differs')
                    ranges[name] = offset, ref
                    (folder / name).write_bytes(read_range(stream, offset, ref))
                record = native.validate_commit(folder, contract, unit)
                require(record == commit, 'Native commit differs from Root acceptance')
                for key, counter in COUNTERS.items():
                    added_costs[key] += record['row']['counters'].get(counter, 0)
                previous[unit] = EpisodeFiles(path, ranges)
                for name in required_names:
                    (folder / name).unlink()
    require(added_costs == acceptance['costs_new'], 'Root native new science spend differs')
    for key in COUNTERS:
        costs[key] += added_costs[key]
    inherited_commits.extend(commits)
    return qualification_before + 4, identity['kernel_id']


def load(base, manifest_ref, contract, eligible, packet, source):
    """Return the original loader ABI: verified episode mapping, costs, manifest."""
    base = Path(base)
    manifest = json.loads(legacy.checked(base, manifest_ref))
    require(manifest['schema'] == SCHEMA and manifest['source_packet_sha256'] == packet
            and manifest['original_contract_sha256'] == legacy.digest(contract)
            and manifest['original_unknown_replayed'] is False and not set(eligible).intersection(UNKNOWN),
            'Flat ACT frontier source or no-replay identity differs')
    original = manifest['legacy']
    require(original['root'] == 'legacy025', 'Exact legacy frontier root required')
    original_frontier = check_ref(original['frontier'], 'FRONTIER.json')
    original_acceptance = check_ref(original['acceptance'], 'ROOT_ACCEPTANCE.json')
    nodes = manifest['nodes']
    inventory(nodes)
    require(bool(nodes) and revision_name(nodes[0]['revision']) == '029'
            and manifest['acceptance'] == nodes[-1]['acceptance'], 'Exact ACT native frontier endpoints required')
    previous, costs, _ = legacy.load(base / original['root'], original_frontier, original_acceptance,
                                      contract, eligible, packet, source)
    inherited_commits = []
    previous_acceptance = original_acceptance
    qualification = 52  # ACT029's original Root-admitted pre-deployment spend.
    kernels = set()
    for node in nodes:
        qualification, kernel = verify_node(base, node, contract, eligible, packet, source, previous,
                                            costs, inherited_commits, qualification, previous_acceptance)
        require(kernel not in kernels, 'Native history reused a provider kernel identity')
        kernels.add(kernel)
        previous_acceptance = node['acceptance']
    require(list(previous) == eligible[:len(previous)]
            and qualification == manifest['qualification_queries_before_next_deployment'],
            'Flat ACT history final prefix or qualification differs')
    return previous, costs, manifest
