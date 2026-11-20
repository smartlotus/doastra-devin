"""Zero-VM M2 preparation: source semantics, new gate and bounded32 proposal."""
from pathlib import Path
from collections import Counter
import ast
import difflib
import hashlib
import io
import json
import math
import statistics
import sys
import time
import unittest

from .gate import CAPS, API_CAPS, sha, require

ROOT = Path(__file__).resolve().parents[2]
PLAN = ROOT / 'plans/pusht_observation_m2_20261021'
REPORT = ROOT / 'reports/pusht_observation_m2_20261021'


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf8') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')


def identity(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def reference(path):
    return dict(path=path.relative_to(ROOT).as_posix(), sha256=sha(path))


def main():
    started = time.process_time()
    require(not (PLAN/'OBSERVATION_CONTRACT.json').exists() and not (REPORT/'PREPARATION.json').exists()
            and not (PLAN/'PUBLIC_TICKET.json').exists(), 'Current preparation/dispatch already exists')
    PLAN.mkdir(exist_ok=True)
    REPORT.mkdir(exist_ok=True)
    m1root = ROOT / 'reports/pusht_pool_a160_20261021_v1/attempt002/m1_transport_v2'
    m1 = read(m1root / 'FINAL_ACCEPTANCE.json')
    require(m1['status'] == 'COMPLETE_TIMING_DIAGNOSIS_SUPPORTED_NOT_COLLECTION_ADMISSION', 'Actual M1 evidence required')
    diagnostic = read(ROOT / 'plans/pusht_pool_a160_20261021_v1/SAVED_TIMING_DIAGNOSTIC_CONTRACT_REVISION003.json')
    old = ROOT / '.runtime/pusht_round2_20261020_v1/bundle'
    parent = read(old / 'ROUND2_CONTRACT.json')
    pool = read(ROOT / 'plans/pusht_pool_a160_20261021_v1/CONTRACT.json')
    require(pool['parent_contract_id'] == parent['contract_id'], 'Old pool ancestry differs')
    scientific = {k: v for k, v in diagnostic['package_inputs'].items() if k.startswith(('pusht_r2/', 'scene/'))}
    original_assets = {a['path']: a['sha256'] for a in parent['assets']}
    for name, checksum in scientific.items():
        require(original_assets[name] == checksum == sha(old / name), 'Production semantic source changed: ' + name)
    admission_path = ROOT / 'reports/pusht_pool_a160_20261021_v1/attempt002/OLD_RAW_ADMISSION.json'
    admission = read(admission_path)
    require(admission['status'] == 'PASS_ALL112_COMMITTED_RAW_AUDITS' and len(admission['audits']) == 112,
            'Reuse only the complete actual112 audit')
    meta = ROOT / 'reports/pusht_round2_20261020_v1/TERMINAL_METADATA_20261021'
    receipts = [read(path) for path in sorted(meta.glob('root_*.COMMITTED.json'))]
    require(len(receipts) == 112, 'Historical committed denominator changed')
    registered = {u['root']: u for u in parent['collection_units']}
    conditions = Counter()
    fingerprints = set()
    checked = []
    for receipt in receipts:
        row = receipt['row']
        audit = admission['audits'][str(row['root'])]
        expected = registered[row['root']]
        require(all(row[k] == expected[k] for k in ('root', 'key', 'condition', 'delta', 'ordinal')),
                'Historical registry/source mismatch')
        require(row['source_contract'] == audit['source_contract'] == parent['contract_id']
                and row['status'] == audit['original_status']
                and row['label_qualified'] == audit['label_qualified'] and audit['raw_hashes_verified'],
                'Actual old raw admission binding differs')
        if row['label_qualified']:
            require(row['status'] == 'QUALIFIED' and row['held_controls'] == 10 and row['replay_ok']
                    and audit['native_fields'] == 22 and row['source'] == 'simulation_expert',
                    'Qualified row label/replay/source semantics differ')
            require(row['initial_fingerprint'] not in fingerprints, 'Duplicate old qualified initial state')
            fingerprints.add(row['initial_fingerprint'])
            conditions[row['condition']] += 1
        checked.append(dict(root=row['root'], status=row['status'], archive_sha256=receipt['sha256'],
                            archive_bytes=receipt['bytes'], row_audit_metadata_match=True))
    require(dict(conditions) == dict(home=52, target_x_p030=47), 'Old qualified counts changed')
    require(parent['label'] == dict(position_m=.015, yaw_deg=5, extra_controls=10, numeric_replay=True),
            'Original label contract differs')
    new = pool['collection_units']
    expected_new = [dict(ordinal=128+i, root=2036104000+i, key=str(2036104000+i)+'|'+
        ('home' if i % 2 == 0 else 'target_x_p030'), condition='home' if i % 2 == 0 else 'target_x_p030',
        delta=[0., 0.] if i % 2 == 0 else [.03, 0.]) for i in range(32)]
    require(new == expected_new, 'Prospective32 registry must not change')
    sealed = set(registered) | set(parent['holdout_roots']) | {2036102999, 2036102112, 2036103112}
    require(not (set(u['root'] for u in new) & sealed), 'Prospective root overlaps sealed data')
    elapsed = sorted(receipt['row']['elapsed_s'] for receipt in receipts)
    sizes = sorted(receipt['bytes'] for receipt in receipts)
    cost = dict(observed_committed_attempts=112, elapsed_sum_s=sum(elapsed), elapsed_mean_s=statistics.mean(elapsed),
        elapsed_median_s=statistics.median(elapsed), elapsed_p95_s=elapsed[math.ceil(.95*len(elapsed))-1],
        elapsed_max_s=max(elapsed), scenario32_at_old_mean_s=32*statistics.mean(elapsed),
        raw_bytes_sum=sum(sizes), raw_bytes_p95=sizes[math.ceil(.95*len(sizes))-1], raw_bytes_max=max(sizes),
        caveat='Committed112 only; UNKNOWN exposure/cost, deployment/audit/provider transfer excluded. New-root/VM timing is not guaranteed.')
    gate = dict(schema='pusht-production-observation-qualification-v2', status='PREPARED_NOT_LAUNCH_AUTHORITY',
        observation_boundary='ORIGINAL_WORLD_POST_STEP_WITHOUT_EXTRA_FORWARD', fixture_root=2036102999,
        fixture_sha256=diagnostic['fixture_sha256'], frames=[0,1,49], trajectory_states=50, trajectory_actions=49,
        native_caps=CAPS, public_api_caps=API_CAPS, native_wall_seconds_max=180,
        gate_sha256=sha(Path(__file__).with_name('gate.py')), M1_worker_sha256=diagnostic['diagnostic_source_sha256'],
        production_assets=diagnostic['package_inputs'], M1_evidence=reference(m1root/'FINAL_ACCEPTANCE.json'),
        environment=dict(archive_sha256='6cf319965ab52bbeb48c49dd918c0f3e9496070478405921738956ec85057378',
            bytes=34088960, native_metadata_sha256=diagnostic['package_inputs']['metadata/OLD_NATIVE_ENVIRONMENT.json']),
        scientific_roots=0, formal_updates=0, old_gate='FAIL_UNCHANGED',
        outer_deadline='Preserve earlier parent alarm and restore its elapsed remaining time, never reset',
        runtime='Future integrated collector source qualification only; no standalone paid M1 repetition authorized')
    gate['contract_id'] = identity(gate)
    write(PLAN/'OBSERVATION_CONTRACT.json', gate)
    proposal = dict(schema='pusht-new32-production-observation-v2-proposal', status='PREPARED_NOT_LAUNCH_AUTHORITY',
        task='M2_PREPARE', observation_contract_id=gate['contract_id'], source='simulation_expert',
        collection_units=new, historical_registered=128, prospective_registered=32, total_denominator=160,
        historical_disclosure='Known retrospective128 plus unopened prospective32; not160 originally preregistered',
        historical_counts=dict(QUALIFIED=99,LABEL_FAIL=8,RESOURCE_CENSORED=5,UNKNOWN=1,NOT_RUN=15),
        historical_NOT_RUN_exposure='UNKNOWN_ORIGINAL_EXIT_MISSING; never replay these IDs',
        old_raw_admission=reference(admission_path), old_qualified_conditions=dict(conditions),
        immutable_production_assets=scientific, production_World_modified=False, label=parent['label'],
        scorer_and_first_strict_min='Original attempt/primitives/rules bytes unchanged; no extra forward in World.step',
        data_semantics=dict(RGB='N+1 dual224x224x3uint8 observations at original read boundary',
            state='N+1 five joint-state values and original time',actions='N absoluteXY actions, no padding rows',
            stats='Only the eventual selected unpadded base24 execution rows; NOT computed in M2'),
        selection=parent['selection'], holdout_roots=parent['holdout_roots'], holdouts_opened=0,
        unit_wall_s=1800,per_unit_sweeps=25,per_unit_live_cap=1000,collection_per_unit_trial_controls=25000,
        proposed_resources=dict(maximum_cpu_assignments=1,maximum_gpu_assignments=0,maximum_lease_seconds=14400,
            collection_active_wall_seconds=7200, maximum_shared_account_decrease_cu=1.,
            mainline_slice_ceiling_cu=5, round_ceiling_cu=20, round_baseline_cu=195,
            round_stop_new_drawdown_cu=19, round_hard_drawdown_cu=20, purchase=False,
            day_stop_new_long='2026-10-21T23:30:00+08:00',day_sync_release='2026-10-21T23:50:00+08:00',
            latest_start_to_fit_full_lease='2026-10-21T19:50:00+08:00'),
        reserve=dict(prepare_and_qualification_s=600,unit_raw_audit_max_s=600,unit_provider_sync_max_s=180,
            closeout_s=600,min_before_root_s=3180,disk_floor_bytes=8*1024**3,
            aggregate_old_plus_new_raw_cap_bytes=16*1024**3,per_root_raw_reservation_bytes=2*1024**3,
            max_unconfirmed_raw=1,max_unconfirmed_age_s=180),
        time_semantics='Collection7200s includes native, seal/audit and provider sync; reserve2580s inside remaining collection phase AND3180s inside remaining lease before opening each root. Qualification is an integrated perVM A-only source check, not another standalone M1 diagnostic.',
        raw_capacity_semantics='16GiB cap counts frozen old3347537920B plus all new archives; require fresh provider available quota for additional output and temporary pending reserve before paid launch.',
        persistence=['Provider OPENED barrier before any newroot native call',
            'Unchanged one_unit local raw sealing; full state-specific raw audit',
            'Provider raw bytes/SHA receipt before provider COMMITTED row/index',
            'No next root while any raw archive is unconfirmed; bounded salvage/release',
            'Output160 dispositions including all failures/censored/UNKNOWN/unopened; no stop when48 found'],
        exit_policy=['Qualification/source drift: zero new roots and close',
            'Lease/cost/STOP/capacity failure: commit safe unit if possible, preserve unconfirmed UNKNOWN and remaining NOT_RUN',
            'Insufficient full1800+600+180+600 reservation: do not open another root',
            'No seed replacement, UNKNOWN replay, budget reset or automatic extra assignment',
            'No full dataset export, GPU/ACT training or manuscript from this proposal'],
        estimated_old_cost=cost, prior_M1_cost_lineage=reference(m1root/'FINAL_ACCEPTANCE.json'),
        remaining_implementation='Provider collection adapter/lease wiring must be bound and tested before dispatch; not yet an executable collector',
        new32_dispatched=False,VM_allocations=0,native_calls_by_preparation=0,formal_updates=0)
    proposal['contract_id'] = identity(proposal)
    write(PLAN/'COLLECTION_PROPOSAL.json', proposal)
    alignment = dict(status='METADATA_AND_SOURCE_SEMANTICS_MATCH_NOT_FRESH_RAW_REAUDIT',
        original_source_contract=parent['contract_id'], scientific_asset_sha256=scientific,
        old_raw_audit_reused=reference(admission_path), checked112=checked, qualified_conditions=dict(conditions),
        label_unchanged=parent['label'], original_World_step_unchanged=True,new_native_calls=0,
        scope='112 receipt/audit/source identities checked; no raw arrays reloaded or oldnative units replayed')
    write(REPORT/'SEMANTIC_ALIGNMENT.json', alignment)
    old_source = (ROOT/'research/pusht_pool_a160_20261021_v1/worker.py').read_text()
    new_source = Path(__file__).with_name('gate.py').read_text()
    def function(source,name):
        node=next(n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name==name)
        return source.splitlines(keepends=True)[node.lineno-1:node.end_lineno]
    diff=''.join(difflib.unified_diff(function(old_source,'compatibility'),function(new_source,'replay_observations'),
        fromfile='closed_worker.py:compatibility (reference only, unchanged)',tofile='new_gate.py:replay_observations'))
    (REPORT/'SOURCE_ROUTE_DIFF.patch').write_text(diff,encoding='utf8')
    suite=unittest.defaultTestLoader.loadTestsFromName('tests.test_m2_observation_contract')
    capture=io.StringIO();tests=unittest.TextTestRunner(stream=capture,verbosity=2).run(suite)
    require(tests.wasSuccessful(),'Focused source-route tests failed')
    (REPORT/'TEST_OUTPUT.txt').write_text(capture.getvalue(),encoding='utf8')
    cpu=time.process_time()-started
    require(cpu<60 and not any(name in sys.modules for name in ['mujoco','torch','numpy']),
            'M2 preparation CPU/native import boundary exceeded')
    write(REPORT/'PREPARATION.json',dict(status='M2_PREPARED_RETURN_TO_SCHEDULER_NOT_DISPATCHED',
        observation_contract_id=gate['contract_id'],collection_proposal_id=proposal['contract_id'],
        tests_passed=tests.testsRun,measured_python_cpu_seconds=cpu,cpu_reservation_s=60,
        VM_allocations=0,native_calls=0,raw_archives_reaudited=0,source_semantics_checked=112,
        old_qualified_reused=99,new_roots_opened=0,formal_updates=0,web_calls=0,
        paid_execution_authorized_by_this_record=False))
    print(json.dumps(dict(status='M2_PREPARED',observation_contract_id=gate['contract_id'],
        collection_proposal_id=proposal['contract_id'],tests=tests.testsRun,cpu_seconds=cpu)))


if __name__ == '__main__': main()
