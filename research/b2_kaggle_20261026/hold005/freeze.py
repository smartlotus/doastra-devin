"""Freeze an unexecuted paired-development hold contrast from existing inputs."""
import json
from pathlib import Path
import numpy as np
from ..intake import sha,need
from .teacher import verify_sources

ROOT=Path(__file__).resolve().parents[3]
BASE=ROOT/'reports/b2_kaggle_20261026'
OUT=BASE/'hold005'


def freeze():
    verify_sources()
    source=BASE/'batch04_recovery002'
    commit=source/'processed/COMMITTED.json'
    need(sha(commit)=='c15bbd3eabfc0145a156361aaeaf9b1955fba5a427ae2e90f8ede08ae28aec09','SOURCE_COMMIT')
    parents=json.loads((source/'processed/PARENT_MAP.json').read_bytes())
    # Prospective deterministic first-four selection from an already exposed set.
    selected=parents[:4];need([p['root'] for p in selected]==[944095,944096,944097,944098],'SOURCE_ORDER')
    inputs=[];units=[]
    for index,p in enumerate(selected):
        root=p['root'];folder=source/'inputs'/f'source_{root}'
        contract_path=folder/'CONTRACT.json';contract=json.loads(contract_path.read_bytes())
        raw=folder/'episodes'/str(root)/'trace.npz'
        need(sha(raw)==p['original_trace_sha256'] and sha(contract_path)==p['source_contract_sha256'],'SOURCE_BYTES')
        with np.load(raw,allow_pickle=False) as z:
            initial={k:z[k][0].tolist() for k in ('object_pose','goal_pose','ee_pose','observation.state','time')}
        inputs.append(dict(root=root,reset_seed=root,original_trace=str(raw.relative_to(ROOT)),
            original_trace_sha256=p['original_trace_sha256'],source_contract_sha256=p['source_contract_sha256'],
            initial_state_reference=initial,role='REUSED_EXPOSED_DEVELOPMENT_CASE_NOT_INDEPENDENT_CONFIRMATION'))
        arms=['original_place','stationary_hold5'] if index%2==0 else ['stationary_hold5','original_place']
        for arm in arms:units.append(dict(unit_id=f'hold005_root{root}_{arm}',root=root,reset_seed=root,arm=arm,
                                        new_run_required=True,old_run_resume=False))
    here=Path(__file__).parent
    plan=dict(revision='B2_HOLD_POLICY_005',status='FROZEN_UNEXECUTED_NO_NATIVE_ADMISSION',
        authority='R0 delegated plan/implementation and CPU synthetic tests only; no native/model/cloud authorization in this work package',
        question='Does inserting exactly five stationary closed-grip commands after the original lift transition increase the unchanged stable_lift5 outcome on four exposed paired development cases?',
        mechanism_scope='Source-teacher timing intervention only; cannot explain student precontact failure or demonstrate learned hold/generalization',
        hypothesis='The current transport transition interrupts slow elevated grasp before five accepted samples; stationary extension may preserve it, but continued contact/dynamics are not assumed.',
        treatment=dict(insert_after='original teacher action that changes lift to transport',extra_action_queries=5,
            command=[0,0,0,1],target='unchanged last accepted control_target',adaptive_to_truth=False,
            base_phase_timer_paused_during_insertion=True,then='original transport phase with original timer0'),
        control='byte-identical original ScriptedExpert',task_spec=contract['task_spec'],
        original_success_unchanged=True,stable_lift5_threshold=5,predicate_sha256=sha(here.parent/'predicate_core.py'),
        inputs=inputs,units=units,selection='first four roots in committed order; reused for mechanism development, never labelled fresh independent roots',
        denominator=dict(paired_roots=4,max_new_episode_attempts=8,additional_independent_roots=0,
            old_source_diagnosed_roots_remains=115,original_twenty_not_added_again=True),
        budget=dict(per_episode_caps=contract['caps'],total_caps={k:v*8 for k,v in contract['caps'].items()},
            max_episode_wall_seconds=180,setup_wall_seconds=360,closeout_wall_seconds=600,total_wall_seconds=2400,
            max_output_bytes=8*67108864,replacements=0,retries=0,training_updates=0,model_calls=0),
        outcomes=dict(primary='paired stable_lift5 candidate-minus-original, full4-root denominator with UNKNOWN explicit',
            secondary=['original full_place','max_lift_ready_streak','accepted action count','lift5 first frame','predicate failure boundary','actual phase/action/clock sequence'],
            directional_support='All4 pairs technically complete, stable_lift5 paired difference>0, and no original-place success changes to candidate failure. Descriptive mechanism support only; no automatic expansion.',
            otherwise='Report unchanged or adverse/unknown result. No threshold change, extra roots, replacement seed, duration search or automatic next experiment.'),
        stop=dict(episode='original success, known policy failure, or240 accepted-control cap; hold consumes same cap and never expands it',
            technical='Identity/init/clock/predicate disagreement, unknown native call or exhausted resource budget stops remaining batch; retain attempted UNKNOWN and unattempted NOT_RUN, no replay.',
            control='Existing owner STOP at accepted-control boundary; no mid-episode restart. Rejected hold proposal is not an accepted hold tick; terminate original episode immediately.'),
        native_requirements=['New owner-bound worker revision; never patch old run or running source',
            'Use original resource/runtime/source identity and existing controller/storage interfaces; no new VM for this preparation',
            'Each arm gets fresh reset with same exact registered seed and paired initial state; verify original reset reference and cross-arm state before outcome acceptance',
            'Preserve source phase-before-action convention and record hold phase; Nactions/N+1states',
            'Original finite counters include constructor/reset/render/cleanup; no uncounted qualifications or automatic retries'],
        code={p.name:sha(p) for p in sorted(here.glob('*.py'))},
        sources=dict(original_batch_commit_sha256=sha(commit),timing_manifest_sha256=sha(BASE/'timing004/MANIFEST.json')),
        execution=dict(native_calls=0,model_calls=0,optimizer_updates=0,episodes=0))
    with (OUT/'PLAN.json').open('x',encoding='utf-8') as stream:json.dump(plan,stream,indent=2)
    print(json.dumps(dict(status=plan['status'],plan_sha256=sha(OUT/'PLAN.json'),paired_roots=4,max_future_episodes=8)))


if __name__=='__main__':freeze()
