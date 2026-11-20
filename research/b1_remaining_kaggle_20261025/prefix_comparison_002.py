"""Compare committed B1 fixed-step prefixes; no provider or controller writes."""
from pathlib import Path
from datetime import datetime,timezone
import hashlib,io,json,tarfile
import psutil
from research.pusht_formal_act_20261024.portable_unit.manifest import read,sha,digest
from research.b1_remaining_kaggle_20261025.segment_schedule import build

ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/'.runtime/b1_remaining_kaggle_20261025/formal_batch001'
OUT=ROOT/'reports/b1_remaining_kaggle_20261025/PREFIX_COMPARISON_002'


def main():
    raw=(BASE/'controller.json').read_bytes();controller=json.loads(raw)
    observed=datetime.now(timezone.utc).isoformat()
    owner=dict(pid=13208,exists=psutil.pid_exists(13208))
    if owner['exists']:
        p=psutil.Process(13208);owner.update(created_epoch=p.create_time(),command=p.cmdline())
    contract_path=ROOT/'.runtime/b1_remaining_kaggle_20261025/original_inputs001/cubeplace_contract.json'
    contract=read(contract_path);schedule=build(contract,read(ROOT/'reports/b1_remaining_kaggle_20261025/COMPLETED_PREFIX_001.json'))
    assert controller['schedule_sha256']==digest(schedule)
    proof=read(ROOT/'reports/b1_remaining_kaggle_20261025/HISTORICAL_DOSE30_CURVE_001.json')['full_state_provider']
    historical=ROOT/'.runtime/b1_remaining_kaggle_20261025/historical_curve001/provider.tar'
    assert sha(historical)==proof['sha256'] and historical.stat().st_size==proof['bytes']
    with tarfile.open(historical) as t:
        data=t.extractfile('g_010000_ffcf6bd930c34196af1f8262295837da.pt').read()
    assert hashlib.sha256(data).hexdigest()==proof['checkpoint_sha256']
    import torch
    old=torch.load(io.BytesIO(data),map_location='cpu',weights_only=False)
    assert old['identity']==proof['identity'] and old['step']==10000 and old['stats']==contract['stats'] and old['recipe']==contract['recipe']
    oldcurve={r['step']:r['l1'] for r in old['validation_history']}
    assert sorted(oldcurve)==list(range(0,10001,1000))
    units=[];curves={};updates=0
    for committed in controller['committed_units']:
        index=committed['index'];unit=BASE/f'unit{index:03}'
        accepted=read(unit/'lifecycle/HOST_ACCEPTANCE.json');archive=Path(accepted['archive'])
        assert sha(archive)==committed['archive_sha256']==accepted['archive_sha256']
        assert accepted['receipt_sha256']==committed['receipt_sha256']
        with tarfile.open(archive) as t:
            end=json.load(t.extractfile('result/TERMINAL.json'));runtime=json.load(t.extractfile('result/RUNTIME.json'))
            child=json.load(t.extractfile('CHILD_EXIT.json'))
            events=[json.loads(line) for line in t.extractfile('result/EVENTS.jsonl') if line.strip()]
        specification=schedule['units'][index]
        assert end['unit']==specification and end['capsule']['sha256']==committed['capsule_sha256'] and end['update_returns']==specification['optimizer_updates']
        assert end['status']=='UNIT_LOCAL_COMPLETE_PENDING_PROVIDER' and not end['stop_requested']
        model=specification['model']['id'];history=end['validation_history']
        assert [r['step'] for r in history]==specification['required_history_after']
        previous=curves.get(model,[]);assert history[:len(previous)]==previous;curves[model]=history
        updates+=specification['optimizer_updates']
        started=[e for e in events if e['event']=='UPDATE_STARTED'];returned=[e for e in events if e['event']=='UPDATE_RETURNED']
        named={e['event']:e for e in events if not e['event'].startswith('UPDATE_')}
        timing=dict(worker_total_s=end['elapsed_s'],owned_child_s=child['elapsed_seconds'],
            construction_restore_s=(started[0]['elapsed_s'] if started else named['VALIDATION_STARTED']['elapsed_s'])-named['CONSTRUCTION_STARTED']['elapsed_s'],
            update_loop_s=returned[-1]['elapsed_s']-started[0]['elapsed_s'] if returned else 0,
            update_call_sum_s=sum(e['metrics']['elapsed_s'] for e in returned),
            validation_s=named['VALIDATION_RETURNED']['elapsed_s']-named['VALIDATION_STARTED']['elapsed_s'],
            local_save_s=named['LOCAL_CAPSULE_SAVED']['elapsed_s']-named['VALIDATION_RETURNED']['elapsed_s'])
        for phase in ['setup','input-verification','archive-operation']:
            timing[phase+'_s']=read(archive.parent/phase/'CHILD_EXIT.json')['elapsed_seconds']
        timing['measured_sequential_phases_s']=sum(timing[k] for k in ['owned_child_s','setup_s','input-verification_s','archive-operation_s'])
        send=read(unit/'lifecycle/SDK_SEND_ATTEMPT.json')['observed_utc'];complete=read(unit/'BATCH_OBSERVATION.json')['observed_utc']
        timing['send_to_complete_observation_s']=(datetime.fromisoformat(complete)-datetime.fromisoformat(send)).total_seconds()
        timing['unattributed_interval_s']=timing['send_to_complete_observation_s']-timing['measured_sequential_phases_s']
        timing['isolated_host_transfer_s']=None
        units.append(dict(index=index,unit=specification,archive=str(archive),archive_sha256=sha(archive),committed=committed,timing=timing,runtime=runtime))
    newcurve={r['step']:r['l1'] for r in curves.get('dose30_seed886102',[])}
    comparison=[dict(step=s,seed886101=oldcurve[s],seed886102=newcurve.get(s),new_minus_old=None if s not in newcurve else newcurve[s]-oldcurve[s]) for s in range(0,10001,1000)]
    unit4={}
    for name in ['PROGRESS.json','BATCH_OBSERVATION.json','UNIT_ERROR.json','UNIT_RESULT.json']:
        path=BASE/'unit004'/name
        if path.exists():unit4[name]=read(path)
    eval_path=contract_path.parent/'EVALUATION_REGISTRATION.json';registration=read(eval_path)
    assert sha(eval_path)==contract['evaluation_registration']['sha256']
    after=read(BASE/'controller.json')
    result=dict(status='COMMITTED_PREFIX_DESCRIPTIVE_COMPARISON',observed_utc=observed,
        controller_snapshot=dict(path=str(BASE/'controller.json'),sha256=hashlib.sha256(raw).hexdigest(),status=controller['status'],stop_requested=controller['stop_requested'],next_index=controller['next_index'],committed_indices=[r['index'] for r in controller['committed_units']],changed_during_analysis=digest(after)!=digest(controller)),
        owner=owner,unit004_observed=unit4,accepted_updates=updates,remaining_original_updates=40000-updates,new_native_episodes=0,
        historical=dict(archive=str(historical),sha256=sha(historical),state_sha256=proof['checkpoint_sha256'],history=old['validation_history'],platform=old['platform']),
        comparison_same_dose30=comparison,all_committed_model_histories=curves,units=units,
        timing_totals={k:sum(u['timing'][k] for u in units) for k in ['worker_total_s','update_loop_s','update_call_sum_s','setup_s','measured_sequential_phases_s']},
        limitations=['All11fixedsteps are retained; future/uncommitted values remain null, no best-step selection.',
          'Historical validation is monitoring only. Runtime/provider/continuous-versus-segmented execution confound causal seed claims.',
          'No independent root-level validation errors or standard errors; no significance or closed-loop success claim.',
          'Setup includes environment operations; host transfer has no independent start/end clocks. Residual intervals include queue/startup/observation delay, not measured transfer.',
          'This is a timestamped controller snapshot; active writer may legitimately advance during or after analysis.'],
        original_completion_and_analysis_entry=dict(
          schedule=dict(path=str(ROOT/'research/b1_remaining_kaggle_20261025/segment_schedule.py'),units=44,training_units=40,updates=40000,model_order=schedule['model_order'],selection=schedule['selection']),
          acceptance_chain=['segment_collection.collect_local: raw archive plus all full-state fields, source/terminal identity and predecessor checks',
            'segment_operation.commit_collected: exact operation, verified release and accepted actual bytes',
            'segment_controller.accept:44orderedunits and40000updates, four fresh models, each final10000; formal_result remainsfalse'],
          current_fully_trained_remaining_models=[m['id'] for m in schedule['model_order'] if curves.get(m['id'],[{}])[-1].get('step')==10000],
          evaluation_registration=dict(path=str(eval_path),sha256=sha(eval_path),contract_id=registration['contract_id'],status=registration['status'],validation=registration['validation'],analysis=registration['analysis'],inference=registration['inference'],remaining_exposure_gate=registration['remaining_exposure_gate']),
          next='After all four remaining fixed-final10000 states pass original full-byte/controller acceptance, combine with the two preserved historical models. Bind final inference export/registered evaluation, retain original development20roots941000..941019 and isolated confirmation40roots942000..942039; reconcile current exposure before native admission. Do not treat registration or this report as a new launcher or authorization.',
          export_interface_limit='Existing inference_export expects original RESULT/COMMITTED/RUN full-state layout. Segmented capsule acceptance is not proof that this export/evaluation bridge is already integrated; root must use/verify the original semantic interface without changing scientific scope.'),
        abnormal_unit004_recovery='If UNIT_ERROR appears, preserve exact task/source and use existing b1-segment-results observe/collect and explicitly verified resume-collected only after owners exit; no automatic resend. This analysis issues no control action.')
    OUT.with_suffix('.json').write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    lines=['# B1 committed-prefix comparison','',f'Observed {observed}. Controller snapshot contains {len(units)} committed units and {updates}/40000 accepted remaining-campaign updates. PID13208 existed: {owner["exists"]}. Newly measured native episodes:0. Only committed segments enter the curve.','',
      '| Fixed step | Historical seed886101 dose30 L1 | New seed886102 dose30 L1 | New minus old |','|---:|---:|---:|---:|']
    for row in comparison:
        value='not committed' if row['seed886102'] is None else f"{row['seed886102']:.9f}"
        delta='—' if row['new_minus_old'] is None else f"{row['new_minus_old']:+.9f}"
        lines.append(f"| {row['step']} | {row['seed886101']:.9f} | {value} | {delta} |")
    lines += ['', 'Every original1000-step boundary is shown, including unavailable future points. No minimum-loss checkpoint is selected. The two curves quantify historical-monitor fit; seed effects remain confounded with runtime/provider and segmentation. Lower L1 does not establish grasp, lift, placement, or task success.','',
      '## Observed time decomposition','', '| Unit | Update loop s | Worker total s | Setup s | All measured sequential phases s |','|---|---:|---:|---:|---:|']
    for u in units:
        t=u['timing'];lines.append(f"| {u['unit']['id']} | {t['update_loop_s']:.3f} | {t['worker_total_s']:.3f} | {t['setup_s']:.3f} | {t['measured_sequential_phases_s']:.3f} |")
    lines += ['', 'Update-loop and worker timers are nested, not additive. The sequential total sums setup, input/predecessor verification, owned training child, and archive operation. Host upload/download durations remain unknown; neither setup nor the send-to-COMPLETE residual is pure transfer. Detailed construction/restore, validation/save and update-call timers are retained in JSON.','',
      '## Current unit004 and owner','',f'Unit004 observation: `{json.dumps(unit4,ensure_ascii=False)}`. This local observation may age while the sole controller continues. No collection, retry, stop, resume, or cloud operation was issued.', '',
      '## Original completion and downstream analysis contract','',
      'Training completion requires44ordered units,40training segments and40000updates across the four originally remaining models, each freshly initialized and fixed at10000updates. The original collect_local → commit_collected → segment_controller.accept chain verifies full-state/source/predecessor/release evidence. Controller completion still leaves formal_result=false; training completion is not native evaluation completion.', '',
      f'The frozen evaluation registration is `{eval_path}` (SHA256 `{sha(eval_path)}`). It requires paired dose comparison within each fixed optimizer seed, paired root-cluster resampling retaining all doses/seeds of each root, development20roots and independent confirmation40roots. Freeze all six final models and analysis before confirmation; retain the full exposure/parent/split audit. Original full CubePlace SuccessTracker remains primary; stable_lift5 stays diagnostic. No new threshold or budget is introduced.', '',
      'The segmented capsule-to-original inference export bridge must be verified against the existing RESULT/COMMITTED/RUN interface before evaluation. This report identifies that required interface; it does not declare that adaptation or native admission completed. Existing original development roots941000..941019 and confirmation roots942000..942039 remain authoritative, including previously consumed exposure.', '',
      'Reproduce: `python -B -m research.b1_remaining_kaggle_20261025.prefix_comparison_002`. The script reads one controller snapshot, raw accepted archives and the SHA-verified historical checkpoint. It only writes this report pair; rerunning updates the observation snapshot.']
    OUT.with_suffix('.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps(dict(updates=updates,next_index=controller['next_index'],comparison=[r for r in comparison if r['seed886102'] is not None],unit004=unit4,timing_totals=result['timing_totals']),indent=2))


if __name__=='__main__':main()
