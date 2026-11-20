"""Limited-source new-ID readout replication; reuse the accepted evaluator kernel."""
from pathlib import Path
import argparse
import hashlib
import io
import json
import math
import os
import sys
import time

ENTRY = time.monotonic()
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'src')]
import numpy as np
from research import readout_endpoint_eval_20261017 as kernel
from research.readout_recovery_controls_20261017 import Incomplete, PauseRequested, verify_sources
from research.skill_recovery.common import write_json

PLAN = ROOT/'plans/20261017_readout_newid_replication'
RUN = ROOT/'runs/readout_newid_replication_20261017'
REPORT = ROOT/'reports/readout_newid_replication_20261017'
SCOPE = 'Limited-source new-ID pool replication; historical local overlap unresolved, not independent confirmation'


def activate():
    # Module globals are per-process, only this new worker uses the new paths.
    # The imported historical source bytes and all old run directories stay intact.
    kernel.PLAN, kernel.RUN = PLAN, RUN
    kernel.storage_roots = lambda: [RUN, PLAN, REPORT, Path(__file__)]


def resolved_sources(c):
    sources=dict(c['source_manifest'])
    for p in sorted((PLAN/'source_revisions').glob('*.json')):
        revision=kernel.read(p)
        if revision['contract_sha256']!=kernel.sha(PLAN/'CONTRACT.json'):
            raise ValueError('Source revision contract mismatch')
        for path, change in revision['changes'].items():
            if sources.get(path)!=change['old']:
                raise ValueError('Source revision parent mismatch')
            sources[path]=change['new']
    return sources


def exact_one_sided(gains, losses):
    n = gains+losses
    return sum(math.comb(n, k) for k in range(gains,n+1))/2**n if n else 1.


def paired_statistics(gap, spatial):
    gap, spatial = np.asarray(gap,dtype=int), np.asarray(spatial,dtype=int)
    d = spatial-gap
    draws = np.random.default_rng(7311).integers(0,len(d),size=(10000,len(d)))
    gains, losses = int((d==1).sum()), int((d==-1).sum())
    return dict(denominator=len(d), gap_successes=int(gap.sum()), spatial_successes=int(spatial.sum()),
                gains=gains,losses=losses,common_successes=int(((gap==1)&(spatial==1)).sum()),
                common_failures=int(((gap==0)&(spatial==0)).sum()),effect_pp=float(d.mean()*100),
                paired_root_bootstrap95_pp=(np.quantile(d[draws].mean(1),[.025,.975])*100).tolist(),
                one_sided_exact_mcnemar_p=exact_one_sided(gains,losses))


def holm_support(stats):
    ordered=sorted(stats,key=lambda k:stats[k]['one_sided_exact_mcnemar_p'])
    first=stats[ordered[0]]['one_sided_exact_mcnemar_p']<=.025
    second=first and stats[ordered[1]]['one_sided_exact_mcnemar_p']<=.05
    rejected={ordered[0]:first,ordered[1]:second}
    supported=all(rejected.values()) and all(v['effect_pp']>0 for v in stats.values())
    return dict(rejected=rejected,alpha=.05,both_positive_and_both_holm_rejections=supported)


def initial_qualification(fingerprint, finite, initially_successful, previous_fingerprints):
    if not finite:
        return 'NONFINITE_INITIAL_STATE'
    if initially_successful:
        return 'INITIAL_SUCCESS_INVALID_NO_ACTION'
    if fingerprint in previous_fingerprints:
        return 'NEW_ID_PHYSICAL_ALIAS'
    return 'ELIGIBLE'


def prepare():
    started=time.monotonic()
    if (PLAN/'CONTRACT.json').exists():
        raise FileExistsError('Preserve existing frozen new-ID contract')
    PLAN.mkdir(parents=True,exist_ok=True);RUN.mkdir(parents=True,exist_ok=True);REPORT.mkdir(parents=True,exist_ok=True)
    design=kernel.read(ROOT/'reports/readout_confirmation_design_20261017/CONTRACT_DRAFT_v2.json')
    candidates=design['candidate_ids']
    if candidates!=list(range(20500001,20500041)):
        raise ValueError('Fixed candidates changed')
    deps=kernel.sources()
    for p in (Path(__file__),ROOT/'reports/readout_newid_replication_20261017/test_config.py'):
        deps[str(p.resolve())]=kernel.sha(p)
    for relative in ('reports/readout_confirmation_design_20261017/CONTRACT_DRAFT_v2.json',
                     'reports/readout_confirmation_design_20261017/SUPPLEMENT.md',
                     'reports/readout_confirmation_design_20261017/CANDIDATE_IDS_v2.json'):
        p=ROOT/relative;deps[str(p)]=kernel.sha(p)
    models=[dict(origin='task',kind=kind,seed=seed,name=f'task_{kind}_seed{seed}')
            for kind in ('GAP','spatial') for seed in (6101,6102)]
    units=[dict(id=f"{root}|{model['name']}",reset=dict(seed=root),model=model,actions_cap=1000)
           for root in candidates for model in models]
    contract=dict(schema='limited-source-newid-readout-replication-v1',scope=SCOPE,
        authority='USER_STANDING_EXPERIMENT_AUTHORIZATION_20261016; Astra finite-source replication adjudication2026-10-17',
        execution_enabled=True,training_allowed=False,teacher_queries=0,feature_reextraction=False,
        local_independence_status='LOCAL_OVERLAP_UNRESOLVED',teacher_training_overlap='UNKNOWN',
        no_unseen_physical_state_claim=True,root_ids=candidates,models=models,unit_order=units,
        stage_caps_s=dict(preparation=1200,evaluation=4800),total_activity_s=6000,
        persistent_bytes=2*1024**3,free_floor_bytes=1024**3,simultaneous_temp_reserve_bytes=32*1024**2,
        counter_caps=dict(attempts=160,actions=160000,queries=26720,physics=8000000,renders=320640),
        source_manifest=deps,initial_rule='first formal reset records full fingerprint, finite and initial-success; same-root resets exact-match; no replacement; invalid or alias prevents registered inference',
        invalid_policy='zero actions/queries, retain qualified-invalid reset evidence for all four fixed endpoints; other roots descriptive only',
        initial_success='invalid under historical original predicate; no zero-step legal success',
        action_contract='unchanged rollout.trajectory H6,1000step,dxy<=.015 AND yaw<=5 after control',
        statistics=dict(per_seed=True,roots_shared=True,root_bootstrap_seed=7311,root_bootstrap_draws=10000,
                        one_sided_exact_mcnemar=True,holm_family_alpha=.05,both_seeds_positive_and_reject_required=True),
        engineering='reuse unchanged counted backend/server and trajectory; zero new engineering episodes',
        old_runs_closed=True,pause_semantics='episode-boundary only, committed units skipped, unknown attempts never replayed',
        historical_costs='separate immutable prior evidence; metadata first pass timing UNKNOWN, external wall upper264s, not refunded or invented as measured debit',
        created_utc=kernel.now())
    # Actual prepare duration is recorded, not a fabricated conservative floor.
    write_json(PLAN/'CONTRACT.json',contract)
    write_json(PLAN/'PREPARATION_ACTIVITY.json',dict(measured_prepare_s=time.monotonic()-started,
        contract_sha256=kernel.sha(PLAN/'CONTRACT.json'),definition='source hashing/configuration/prepublication measured activity; metadata-history costs separate'))
    print(json.dumps(dict(status='FROZEN',scope=SCOPE,units=160,contract_sha256=kernel.sha(PLAN/'CONTRACT.json'))))


class IneligibleInitial(RuntimeError):
    pass


class NewRootGuard:
    def __init__(self,backend,budget,root):
        self.backend,self.budget,self.root=backend,budget,root
        self.fingerprint=None
    def __getattr__(self,name):return getattr(self.backend,name)
    def reset(self,condition,seed):
        from research.fte_followup.recovery_validation import physical_initial_state
        obs=self.backend.reset(condition,seed)
        fingerprint,payload=physical_initial_state(self.backend)
        self.fingerprint=fingerprint
        truth=self.backend.truth(obs)
        finite=all(np.isfinite(v).all() for v in payload.values()) and all(np.isfinite(truth[k]) for k in ('dxy','yaw_error_deg'))
        initial_success=bool(truth['dxy']<=.015 and truth['yaw_error_deg']<=5.)
        roots=self.budget.state.setdefault('root_qualifications',{})
        key=str(seed)
        if key in roots:
            record=roots[key]
            if record['fingerprint']!=fingerprint:
                raise ValueError('Same-root initial physical state changed across endpoints')
            if record['initial_success']!=initial_success or record['finite']!=finite:
                raise ValueError('Same-root initial eligibility changed')
        else:
            prior={v['fingerprint'] for v in roots.values()}
            qualification=initial_qualification(fingerprint,finite,initial_success,prior)
            record=dict(seed=seed,fingerprint=fingerprint,finite=finite,initial_success=initial_success,
                        qualification=qualification,initial_dxy_m=float(truth['dxy']),initial_yaw_deg=float(truth['yaw_error_deg']),
                        observed_as_part_of_formal_reset=True)
            buffer=io.BytesIO();np.savez_compressed(buffer,**payload);data=buffer.getvalue()
            kernel.admit_bytes(self.budget.c,len(data)+4096)
            state_path=RUN/'root_qualifications'/f'{seed}.npz';state_path.parent.mkdir(parents=True,exist_ok=True)
            with state_path.open('xb') as f:f.write(data)
            record['physical_payload_sha256']=kernel.sha(state_path)
            roots[key]=record;self.budget.save()
            write_json(RUN/'root_qualifications'/f'{seed}.json',record)
        # A new-ID alias still gets a descriptive trajectory; inference is invalid.
        if not finite or initial_success:
            raise IneligibleInitial(record['qualification'])
        return obs


def evaluate_unit(c,budget,backend,server,unit):
    from research.skill_recovery import rollout,common
    key=unit['id']
    if kernel.stop_requested():raise PauseRequested('episode boundary user STOP')
    budget.reserve(key,1000);backend.key=key;server.key=key
    budget.state['units'][key]['instance_id']=server.instance;budget.save()
    guard=NewRootGuard(backend,budget,unit['reset']['seed'])
    try:
        row,arrays=rollout.trajectory(guard,server,condition=common.condition_for_cell('home'),
            reset_seed=unit['reset']['seed'],inference_seed=1000000+unit['reset']['seed'],
            mode='h6',horizon=6,executed_length=6,max_steps=1000,record_images=False)
    except IneligibleInitial as e:
        actual=budget.state['units'][key]['actual']
        if actual!=dict(attempts=1,actions=0,queries=0,physics=0,renders=4):
            raise ValueError('Ineligible initial reset counter mismatch')
        budget.state['units'][key].update(status='QUALIFIED_INVALID_NO_ACTION',qualification=str(e),
            initial_state_sha256=guard.fingerprint,no_episode_receipt=True)
        budget.tick();return
    row.update(model=unit['model']['name'],engineering=False,instance_id=server.instance,
               initial_state_sha256=guard.fingerprint,teacher_queries=0)
    expected=dict(attempts=1,actions=row['steps'],queries=row['generations'],physics=row['steps']*50,renders=row['steps']*2+4)
    if budget.state['units'][key]['actual']!=expected:
        raise ValueError('Inherited actual counter formula changed')
    kernel.write_episode(c,key,row,arrays,False)
    budget.state['units'][key].update(status='COMMITTED',row=row);budget.tick()
    print(json.dumps(dict(unit=key,success=row['success'],steps=row['steps'],committed=sum(u['status']=='COMMITTED' for u in budget.state['units'].values()))),flush=True)


def analyze(c,budget):
    from research.skill_recovery.common import episode_unit
    rows=[];invalid=[]
    for unit in c['unit_order']:
        entry=budget.state['units'].get(unit['id'])
        if not entry:raise Incomplete('Missing fixed unit, not a complete comparison')
        if entry['status']=='QUALIFIED_INVALID_NO_ACTION':
            invalid.append(dict(unit=unit['id'],qualification=entry['qualification']));continue
        if entry['status']!='COMMITTED':raise Incomplete('Unknown or incomplete attempt')
        saved=episode_unit(RUN,'evaluation',unit['id'])
        if saved is None or saved[0]!=entry['row']:raise Incomplete('Saved episode/payload hash mismatch')
        rows.append(entry['row'])
    aliases=[v for v in budget.state['root_qualifications'].values() if v['qualification']=='NEW_ID_PHYSICAL_ALIAS']
    valid_comparison=not invalid and not aliases and len(rows)==160
    # All counted chunk events are reconciled, including last partial H6 chunk.
    events={f"{r['reset_seed']}|{r['model']}":[] for r in rows}
    log=RUN/'QUERY_EVENTS.jsonl'
    if log.exists():
        with log.open() as f:
            for line in f:
                e=json.loads(line)
                if e['episode'] not in events:raise Incomplete('Query event for nonexistent trajectory')
                events[e['episode']].append(e)
    for key,values in events.items():
        unit=budget.state['units'][key];row=unit['row']
        saved=episode_unit(RUN,'evaluation',key)
        actions=saved[1]['action_xy']
        if len(values)!=row['generations']:raise Incomplete('Logged query count mismatch')
        for index,event in enumerate(values):
            offset=index*6;count=min(6,len(actions)-offset)
            chunk=np.asarray(event['physical_chunk'],dtype=actions.dtype)
            if event['action_offset']!=offset or event['query_index']!=index+1 or event['instance_id']!=row['instance_id'] or not np.array_equal(chunk[:count],actions[offset:offset+count]):
                raise Incomplete('Logged proposal/executed action mismatch')
    stats={}
    if valid_comparison:
        mapping={(r['reset_seed'],r['model']):int(r['success']) for r in rows}
        for seed in (6101,6102):
            stats[str(seed)]=paired_statistics([mapping[r,f'task_GAP_seed{seed}'] for r in c['root_ids']],
                                              [mapping[r,f'task_spatial_seed{seed}'] for r in c['root_ids']])
    holm=holm_support(stats) if valid_comparison else None
    return dict(scope=SCOPE,contract_digest=kernel.sha(PLAN/'CONTRACT.json'),rows=rows,
        registered_units=160,descriptive_episode_rows=len(rows),invalid_units=invalid,physical_aliases=aliases,
        registered_comparison_complete=valid_comparison,per_seed=stats,holm=holm,
        scientific_reading=('FIXED_ENDPOINT_BENEFIT_SUPPORTED_IN_THIS_NEW_ID_POOL' if holm and holm['both_positive_and_both_holm_rejections'] else
                            'INSUFFICIENT_OR_INCONSISTENT_EVIDENCE' if valid_comparison else 'INCOMPLETE_FOR_REGISTERED_COMPARISON'),
        local_overlap='UNRESOLVED outside indexed sources',teacher_overlap='UNKNOWN',independent_confirmation=False,
        student_learning_during_evaluation=False,query_log_sha256=kernel.sha(log) if log.exists() else None)


def run():
    from research.skill_recovery.common import worker_session
    activate();c=kernel.read(PLAN/'CONTRACT.json')
    if (RUN/'RESULT.json').exists():raise FileExistsError('Closed result, no rerun')
    budget=None;backend=None;servers={};result=None;error=None
    with worker_session(RUN,stage='limited-source-newid-replication',device='cuda'):
        try:
            budget=kernel.Budget(c);budget.stage='preparation';budget.anchor=ENTRY
            prep=kernel.read(PLAN/'PREPARATION_ACTIVITY.json')
            if not budget.state.get('measured_prepare_added'):
                budget.state['spent_s']['preparation']+=prep['measured_prepare_s']
                budget.state['measured_prepare_added']=True
            budget.enter('preparation');verify_sources(resolved_sources(c));budget.tick()
            tests=kernel.read(PLAN/'LOCAL_ACCEPTANCE.json')
            if tests['source_sha256']!=kernel.sha(Path(__file__)) or tests['contract_sha256']!=kernel.sha(PLAN/'CONTRACT.json') or not tests['accepted']:
                raise ValueError('Current-source local acceptance missing')
            if not budget.state.get('measured_validation_added'):
                budget.state['spent_s']['preparation']+=tests['measured_cpu_test_s']
                budget.state['measured_validation_added']=True;budget.tick()
            budget.enter('preparation')
            backend=kernel.CountedBackend(budget);servers=kernel.load_instances(c,budget)
            budget.enter('evaluation')
            for unit in c['unit_order']:
                prior=budget.state['units'].get(unit['id'])
                if prior and prior['status'] in ('COMMITTED','QUALIFIED_INVALID_NO_ACTION'):continue
                evaluate_unit(c,budget,backend,servers[unit['model']['name']],unit)
            result=analyze(c,budget);budget.state['status']='COMPLETE'
        except PauseRequested as exc:
            if budget:budget.state.update(status='PAUSED',reason=str(exc))
            else:error=exc
        except BaseException as exc:
            error=exc
            if budget:budget.state.update(status='INCOMPLETE',error=f'{type(exc).__name__}: {exc}')
        finally:
            try:
                for server in servers.values():server.close()
                if backend:backend.close()
                if budget:
                    if budget.state['status']=='COMPLETE':budget.state['spent_s'][budget.stage]+=5.
                    budget.close()
            except BaseException as exc:
                error=exc
                if budget:budget.state.update(status='INCOMPLETE_TERMINAL',error=str(exc),session_open=None);budget.save()
            if budget:
                if not error and result is not None and budget.state['status']=='COMPLETE':
                    started=time.monotonic()
                    result.update(status='COMPLETE',terminal_budget_sha256=kernel.sha(RUN/'BUDGET.json'),
                                  new_budget=budget.state,terminal_tail_conservative_s=5)
                    kernel.admit_bytes(c,len(json.dumps(result).encode())+4096)
                    write_json(RUN/'RESULT.json',result)
                    if time.monotonic()-started>5.:
                        os.replace(RUN/'RESULT.json',RUN/'UNACCEPTED_RESULT_PUBLICATION.json')
                        budget.state.update(status='INCOMPLETE_PUBLICATION',error='Publication exceeded5s charged tail')
                        budget.save();error=Incomplete('publication tail exceeded')
                write_json(RUN/'STATUS.json',dict(status=budget.state['status'],reason=budget.state.get('reason'),
                    committed=sum(u['status']=='COMMITTED' for u in budget.state['units'].values()),
                    qualified_invalid=sum(u['status']=='QUALIFIED_INVALID_NO_ACTION' for u in budget.state['units'].values()),
                    updated_utc=kernel.now(),scope=SCOPE))
            else:
                write_json(RUN/'STATUS.json',dict(status='INCOMPLETE',reason=str(error),scope=SCOPE))
        if error:raise error


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('command',choices=['prepare','evaluate'])
    args=parser.parse_args();prepare() if args.command=='prepare' else run()
