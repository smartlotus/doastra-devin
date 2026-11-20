"""Read immutable B1 prefixes and write descriptive evidence; never control runs."""
from datetime import datetime, timezone
import json
from pathlib import Path
import statistics
import tarfile
from research.pusht_formal_act_20261024.portable_unit.manifest import read, sha, digest

ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/'.runtime/b1_remaining_kaggle_20261025/formal_batch001'
REPORT=ROOT/'reports/b1_remaining_kaggle_20261025/SEED886102_PREFIX_ANALYSIS_001'


def document(t,name):
    return json.load(t.extractfile(name))


def unit_analysis(index):
    unit=BASE/f'unit{index:03d}'
    data=unit/'download/files' if index==0 else unit/'recovery001/download/files'
    export=unit/'export' if index==0 else unit/'recovery001/export'
    accepted=read(export/'B1_PREDECESSOR_ACCEPTANCE.json')
    archive=data/'RESULTS.tar'
    assert sha(archive)==accepted['archive_sha256']
    assert sha(export/'state.pt')==accepted['capsule_sha256']
    with tarfile.open(archive) as t:
        end=document(t,'result/TERMINAL.json');runtime=document(t,'result/RUNTIME.json')
        child=document(t,'CHILD_EXIT.json')
        events=[json.loads(line) for line in t.extractfile('result/EVENTS.jsonl') if line.strip()]
    named={e['event']:e for e in events if not e['event'].startswith('UPDATE_')}
    updates=[e for e in events if e['event']=='UPDATE_RETURNED']
    starts=[e for e in events if e['event']=='UPDATE_STARTED']
    assert len(updates)==accepted['optimizer_updates']==end['update_returns']
    construction_until=starts[0]['elapsed_s'] if starts else named['VALIDATION_STARTED']['elapsed_s']
    timing=dict(construction_and_restore_s=construction_until-named['CONSTRUCTION_STARTED']['elapsed_s'],
        update_call_sum_s=sum(e['metrics']['elapsed_s'] for e in updates),
        update_loop_wall_s=(updates[-1]['elapsed_s']-starts[0]['elapsed_s']) if updates else 0,
        validation_s=named['VALIDATION_RETURNED']['elapsed_s']-named['VALIDATION_STARTED']['elapsed_s'],
        local_save_s=named['LOCAL_CAPSULE_SAVED']['elapsed_s']-named['VALIDATION_RETURNED']['elapsed_s'],
        worker_total_s=end['elapsed_s'],owned_child_total_s=child['elapsed_seconds'])
    for phase in ('setup','input-verification','archive-operation'):
        timing[phase+'_s']=read(data/phase/'CHILD_EXIT.json')['elapsed_seconds']
    timing['sequential_owned_phase_sum_s']=sum(timing[k] for k in ('setup_s','input-verification_s','owned_child_total_s','archive-operation_s'))
    begin=read(unit/'lifecycle/SDK_SEND_ATTEMPT.json')['observed_utc']
    finish=read(unit/'BATCH_OBSERVATION.json')['observed_utc']
    timing['host_send_attempt_to_complete_observation_s']=(datetime.fromisoformat(finish)-datetime.fromisoformat(begin)).total_seconds()
    timing['unattributed_host_interval_s']=timing['host_send_attempt_to_complete_observation_s']-timing['sequential_owned_phase_sum_s']
    timing['host_upload_download_transfer_s']=None
    return dict(unit=accepted['unit'],accepted_updates=accepted['optimizer_updates'],native_episodes=0,
        validation_history=end['validation_history'],timing=timing,runtime=runtime,
        update_loss_summary=None if not updates else dict(first=updates[0]['metrics']['loss'],last=updates[-1]['metrics']['loss'],mean=statistics.mean(e['metrics']['loss'] for e in updates)),
        archive=dict(path=str(archive),sha256=sha(archive),bytes=archive.stat().st_size),
        acceptance=dict(path=str(export/'B1_PREDECESSOR_ACCEPTANCE.json'),sha256=sha(export/'B1_PREDECESSOR_ACCEPTANCE.json')))


def main():
    prefix=read(ROOT/'reports/b1_remaining_kaggle_20261025/COMPLETED_PREFIX_001.json')
    contract_path=ROOT/'.runtime/b1_remaining_kaggle_20261025/original_inputs001/cubeplace_contract.json'
    contract=read(contract_path);evidence={}
    for key,item in prefix['evidence'].items():
        path=ROOT/item['path'];assert sha(path)==item['sha256'];evidence[key]=dict(path=str(path),sha256=sha(path))
    with tarfile.open(evidence['first_archive']['path']) as t:
        old_binding=document(t,'STUDENT_BINDING.json')['model']
        old_episode=document(t,'native/episode.json')
        first_training=document(t,'TRAINING_RESULT.json')
        assert old_binding['data_contract_id']==contract['contract_id']
        assert old_binding['recipe']==contract['recipe']
        assert old_binding['shared_stats_sha256']==digest(contract['stats'])
    with tarfile.open(evidence['second_archive']['path']) as t:
        old120=document(t,'runs/b1-fresh120-20261023/models/dose120_seed886101/RESULT.json')
        old_contract=document(t,'first_inference/TRAINING_CONTRACT.json')
        assert old_contract['data_contract']==contract['contract_id']
        assert old_contract['recipe']==contract['recipe']
        old_logs=[json.loads(line) for line in t.extractfile('children/b1-fresh120-20261023_train/stdout.log') if line.strip().startswith(b'{')]
        old_platform=document(t,'runs/b1-fresh120-20261023/RUN.json')['platform']
    sources=[]
    for relative in ('cubeplace_unit/adapter.py','cubeplace_unit/model_backend.py','cubeplace_unit/vendor_model.py','cubeplace_unit/vendor_data.py'):
        new=contract_path.parent/relative;old=ROOT/'.runtime/b1_confirmed_bootstrap_20261024/source001/package'/relative
        assert sha(old)==sha(new)
        sources.append(dict(relative_path=relative,sha256=sha(new),historical_source=str(old),new_source=str(new)))
    units=[unit_analysis(0),unit_analysis(1)]
    history=units[1]['validation_history'];assert history[0]==units[0]['validation_history'][0]
    v0,v1=[r['l1'] for r in history]
    result=dict(status='IMMUTABLE_PREFIX_DESCRIPTIVE_ANALYSIS',observed_utc=datetime.now(timezone.utc).isoformat(),
        scope='Only accepted unit000/unit001; active later units excluded; no provider calls or run mutation',
        original_contract=dict(path=str(contract_path),sha256=sha(contract_path),contract_id=contract['contract_id'],recipe=contract['recipe'],
          validation_role=contract['validation_source_and_role'],validation_ids=contract['data']['validation_ids'],training_ids=contract['data']['base30_ids']),
        metric=dict(name='normalized action masked L1',anchors_per_episode=4,validation_episodes=len(contract['data']['validation_ids']),
          semantics='4 linspace anchors per episode, 16-step chunks; sum absolute normalized 4-channel action errors over non-padding tokens, divide by non-padding tokens times 4; RNG restored; historical monitor only, not selection',
          source_identity=sources,old_and_new_data_contract_identical=True,old_and_new_recipe_identical=True,
          cross_platform_bitwise_equivalence_claimed=False),
        original_prefix_evidence=evidence,new_units=units,
        same_dose_seed_comparison=dict(dose=30,steps=[0,1000],seed886102=[v0,v1],seed886101=[None,None],
          status='UNAVAILABLE_HISTORICAL_DOSE30_VALIDATION_HISTORY',
          explanation='The pinned first archive contains delivery/native evidence and training completion receipt, not model RESULT.json or full checkpoint; local sparse OBS_*_STATE snapshots have no validation L1. Do not substitute dose120.'),
        new_seed_change=dict(absolute_l1_reduction=v0-v1,relative_l1_reduction=(v0-v1)/v0,accepted_optimizer_updates=1000,native_episodes=0),
        historical_dose120=dict(model='dose120_seed886101',validation_history=old120['validation_history'],
          total_elapsed_s=old120['elapsed'],platform=old_platform,
          checkpoint_copy_readback_seconds_sum=sum(e.get('copy_readback_seconds',0) for e in old_logs if e.get('event')=='CHECKPOINT_COMMITTED'),
          usage='Context only: different training dose; not a same-dose seed comparison or hardware speed comparison'),
        historical_dose30=dict(formal_updates=first_training['formal_optimizer_updates'],native_episode=old_episode),
        findings=['The accepted 1000-update prefix shows substantial held-out historical-monitor fitting improvement; total optimization failure at this prefix is not supported.',
          'Seed-specific generalization and optimization variance cannot be separated: same-dose historical step0/1000 validation values are missing, and provider/runtime also differ.',
          'No new student closed-loop behavior is measured. Historical seed886101 dose30 failed one 240-control development episode after10000 updates; this illustrates that training completion alone does not imply task success.',
          'Setup153.96s exceeds the new training-unit worker66.95s. Transport durations are not independently timestamped; setup and residual host intervals must not be labeled pure transfer time.'],
        next_evidence='Continue the existing frozen schedule and fixed-final policy. Recover the original dose30 RESULT.json or full-state history to enable same-dose seed comparison; later registered native evaluation is needed for behavior. No new experiment, threshold or budget is introduced.',
        limitations=['Two points only for new seed; validation is historical monitoring, not independent confirmation.',
          'No per-episode validation errors were saved here; no confidence interval or seed significance test.',
          'Host upload/download receipts lack start/end timestamps. Local filesystem mtimes are not used as transfer clocks.',
          'Send-to-COMPLETE observation includes queue, startup, provider overhead and polling delay; residual is unattributed.',
          'Old dose120 runs continuous with synchronous Drive checkpointing; new segment cold starts on Kaggle. Elapsed fields are not interchangeable.'])
    REPORT.with_suffix('.json').write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    t=units[1]['timing']
    text=f'''# B1 seed 886102: accepted prefix analysis

Scope: immutable unit000 and unit001 only; 1000 accepted optimizer updates and 0 new native episodes. Later active units are excluded. Original contract `{contract['contract_id']}` remains unchanged.

## Validation evidence and comparability

| Dose | Seed | Step 0 normalized L1 | Step 1000 normalized L1 | Interpretation |
|---|---|---:|---:|---|
| 30 | 886102 | {v0:.9f} | {v1:.9f} | Accepted raw terminal history; decrease {(v0-v1)/v0:.2%} |
| 30 | 886101 | unavailable | unavailable | Pinned delivery archive lacks training validation history |
| 120 | 886101 | {old120['validation_history'][0]['l1']:.9f} | {old120['validation_history'][1]['l1']:.9f} | Different dose; context only, not a seed comparison |

The validator, data adapter, model backend and batch/normalization source are byte-identical to the historical dose30 source. Both historical models bind the same data contract, recipe and normalization. Validation uses 9 historical monitoring episodes and 4 evenly spaced anchors per episode, predicts 16-step chunks, masks padding, and aggregates absolute normalized error over the four action channels. RNG state is restored. These are monitoring values, not a selection or independent-confirmation criterion.

The new prefix weakens the claim that this recipe cannot optimize at all: validation L1 decreased by {v0-v1:.6f}. It does not separate seed sensitivity, remaining optimization difficulty, closed-loop distribution shift or representation limitations. The historical dose30 step0/1000 values have not been recovered from the available original delivery archive and sparse observations. No substitution, interpolation or significance claim is made. Historical dose120 reached final L1 {old120['validation_history'][-1]['l1']:.9f}; this is not the matched comparator.

## Measured timing

| Non-overlapping outer phase | initial0 seconds | step1000 seconds |
|---|---:|---:|
| Setup | {units[0]['timing']['setup_s']:.3f} | {t['setup_s']:.3f} |
| Input/predecessor verification | {units[0]['timing']['input-verification_s']:.3f} | {t['input-verification_s']:.3f} |
| Owned training child | {units[0]['timing']['owned_child_total_s']:.3f} | {t['owned_child_total_s']:.3f} |
| Archive operation | {units[0]['timing']['archive-operation_s']:.3f} | {t['archive-operation_s']:.3f} |
| Sum of measured owned phases | {units[0]['timing']['sequential_owned_phase_sum_s']:.3f} | {t['sequential_owned_phase_sum_s']:.3f} |

Within step1000's worker ({t['worker_total_s']:.3f}s), construction/restore consumed {t['construction_and_restore_s']:.3f}s, the update loop {t['update_loop_wall_s']:.3f}s, validation {t['validation_s']:.3f}s, and local save {t['local_save_s']:.3f}s. The sum of 1000 update-call timers is {t['update_call_sum_s']:.3f}s; it is nested inside the loop and must not be added again. Owned-child wall time additionally includes interpreter/startup/exit overhead.

Send intent to first COMPLETE observation was {t['host_send_attempt_to_complete_observation_s']:.3f}s. Its {t['unattributed_host_interval_s']:.3f}s residual beyond measured phases mixes queue, provider startup/overhead and observation delay. Host predecessor upload and result download lack trustworthy start/end timings; their durations are **unknown**, not zero. Setup includes environment work and cannot be labeled pure transfer. The old continuous dose120 elapsed value ({old120['elapsed']:.3f}s for10000updates) also includes a different checkpoint/publication lifecycle and is not a compute-speed comparator.

## Scientific limits and next evidence

The new seed has no native behavior evidence. The historical dose30 final model's one development episode (root941001) timed out after240 controls without lift or full success; that historical failure is not a new-seed outcome. Loss reduction cannot establish closed-loop success, independent generalization or method novelty.

Continue the already frozen schedule without changing thresholds, final-checkpoint selection or budget. Recover historical dose30's original RESULT.json or full-state validation history for the matched seed comparison. Registered native evaluation remains necessary to establish behavior. No new run or provider operation was issued for this analysis.

## Reproduction

Run `python -B -m research.b1_remaining_kaggle_20261025.prefix_analysis`. The companion JSON lists absolute raw archive/acceptance paths, SHA256 identities, source comparisons, complete available curves and timing decomposition. The script asserts original evidence hashes and accepted archive/capsule bytes; it writes only these two analysis reports.
'''
    REPORT.with_suffix('.md').write_text(text,encoding='utf-8')
    print(json.dumps(dict(report=str(REPORT.with_suffix('.json')),relative_l1_reduction=(v0-v1)/v0,timing=t)))


if __name__=='__main__':main()
