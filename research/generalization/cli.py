"""Offline preparation commands. There is deliberately no collect/train/launch command."""
import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from research.generalization.contracts import audit_catalog, compile_plan, digest, read_json, validate_design, write_new
from research.generalization.acquisition import allocate, paired_scores
from research.generalization.analysis import summarize


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    commands=parser.add_subparsers(dest='command',required=True)
    plan=commands.add_parser('plan')
    plan.add_argument('--design',required=True);plan.add_argument('--catalog');plan.add_argument('--occupied')
    proposal=commands.add_parser('propose')
    proposal.add_argument('--design',required=True);proposal.add_argument('--outcomes',required=True)
    proposal.add_argument('--strategy',choices=['paired_risk','uniform'],default='paired_risk')
    audit=commands.add_parser('audit-catalog');audit.add_argument('--catalog',required=True)
    legacy=commands.add_parser('audit-legacy');legacy.add_argument('--dataset',required=True)
    analysis=commands.add_parser('summarize');analysis.add_argument('--input',required=True)
    analysis.add_argument('--design',required=True);analysis.add_argument('--endpoint',choices=['shifted','home'],default='shifted')
    collection=commands.add_parser('import-collection')
    collection.add_argument('--collection',required=True);collection.add_argument('--design',required=True)
    collection.add_argument('--cohort',required=True)
    collection.add_argument('--purpose',choices=['historical_development','new_cohort'],required=True)
    bundle=commands.add_parser('prepare-bundle')
    bundle.add_argument('--collection-receipt',required=True);bundle.add_argument('--design',required=True)
    bundle.add_argument('--directory',required=True)
    training=commands.add_parser('prepare-training')
    training.add_argument('--bundle-receipt',required=True);training.add_argument('--collection-receipt',required=True)
    training.add_argument('--design',required=True);training.add_argument('--allocation',required=True)
    training.add_argument('--optimizer-seed',required=True,type=int);training.add_argument('--hours',required=True,type=float)
    training.add_argument('--run-path',required=True)
    outcomes=commands.add_parser('import-outcomes')
    outcomes.add_argument('--run',required=True);outcomes.add_argument('--config',required=True);outcomes.add_argument('--model',required=True)
    collect_request=commands.add_parser('prepare-collection')
    collect_request.add_argument('--design',required=True);collect_request.add_argument('--cohort',required=True)
    collect_request.add_argument('--hours',required=True,type=float)
    n9_audit=commands.add_parser('n9-audit')
    n9_audit.add_argument('--run',required=True);n9_audit.add_argument('--config',required=True)
    n9_audit.add_argument('--final-report',required=True)
    n9_audit.add_argument('--candidates',default='joint_x_m020,joint_x_p020,joint_y_m020,joint_y_p020')
    n9_audit.add_argument('--budget',type=int,default=16);n9_audit.add_argument('--max-per-cell',type=int,default=8)
    n9_audit.add_argument('--replicates',type=int,default=500);n9_audit.add_argument('--min-anchor',type=int,default=5)
    n9_audit.add_argument('--out-dir',required=True)
    prepare_repeat=commands.add_parser('prepare-repeat');prepare_repeat.add_argument('--config',required=True)
    prepare_selection=commands.add_parser('prepare-selection')
    prepare_selection.add_argument('--config',required=True);prepare_selection.add_argument('--occupied')
    pairing=commands.add_parser('pairing-increment')
    pairing.add_argument('--run',default='runs/n9_spatial_response_5703c375964a')
    pairing.add_argument('--final-report',default='reports/n9_spatial_response_5703c375964a/final/REPORT.json')
    pairing.add_argument('--out-dir',default='reports/l1_pairing_increment')
    repeat_analysis=commands.add_parser('repeat-analysis')
    repeat_analysis.add_argument('--run',required=True);repeat_analysis.add_argument('--n9-run',required=True)
    repeat_analysis.add_argument('--config',required=True);repeat_analysis.add_argument('--out-dir',required=True)
    for command in (plan,proposal,audit,legacy,analysis,collection,bundle,training,outcomes,collect_request,
                    n9_audit,prepare_repeat,prepare_selection,repeat_analysis,pairing):command.add_argument('--out',required=True)
    args=parser.parse_args(argv)
    if args.command=='plan':
        result=compile_plan(read_json(args.design),read_json(args.catalog) if args.catalog else None,
                            read_json(args.occupied) if args.occupied else ())
    elif args.command=='propose':
        design=validate_design(read_json(args.design));settings=design['acquisition']
        payload=read_json(args.outcomes)
        if payload.get('origin')=='verified_n9_development':
            from research.generalization.adapters import verify_development_outcomes
            verify_development_outcomes(payload)
        scores=paired_scores(payload,list(design['candidate_pool']),
                             design['seed_windows']['development'],settings['min_anchor_success'])
        result=allocate(scores,settings['attempt_budget'],settings['home_fraction'],
                        settings['max_per_cell'],args.strategy)
        result['scores']=scores
        result['input_evidence']='SYNTHETIC' if payload.get('synthetic') is True else 'DEVELOPMENT_INPUT_NOT_REPLAY_VERIFIED'
        if payload.get('origin')=='verified_n9_development':result['input_evidence']='VERIFIED_DEVELOPMENT_RECORDS'
        result['input_digest']=digest(payload)
        result['design_digest']=digest(design)
    elif args.command=='audit-catalog':result=audit_catalog(read_json(args.catalog))
    elif args.command=='audit-legacy':
        source=read_json(args.dataset)
        if source.get('source')!='simulation_expert':raise ValueError('wrong legacy dataset source')
        rows=[{'id':r['id'],'sha256':r['sha256'],'seed':r['seed'],'cell':r['cell'],
               'cohort':'legacy_collection','split':'confirmation' if r['split']=='test' else r['split'],
               'source':r['source'],'accepted':r['quality']['accepted']} for r in source['episodes']]
        result=audit_catalog(rows)
        result['independent_cohorts_available_for_new_pilot']=0
        result['scope']='Existing collection, inspected previously. Not a new independent cohort or confirmation set.'
    elif args.command=='prepare-collection':
        from research.generalization.adapters import collection_request
        result=collection_request(read_json(args.design),args.cohort,args.hours)
    elif args.command=='n9-audit':
        from research.generalization import n9_diagnostics as diag
        candidates=[name.strip() for name in args.candidates.split(',') if name.strip()]
        payload,table,stability,coincidence,traces,support=diag.run_audit(
            args.run,args.config,args.final_report,candidates,args.budget,args.max_per_cell,
            replicates=args.replicates,min_anchor_success=args.min_anchor)
        destination=ROOT/args.out_dir;destination.mkdir(parents=True,exist_ok=True)
        transitions={'schema':'post-n9-transitions-v1','research_track':'L1',
                    'source':args.run,'audit_identity':payload['identity'],'table':table}
        transitions_path=destination/'TRANSITIONS.csv'
        with transitions_path.open('w',newline='',encoding='utf-8') as handle:
            writer=csv.writer(handle)
            writer.writerow(['model_id','condition_id','kind','target_only','pairs','home_success_pairs',
                            'retained_success','gain','loss','both_fail','loss_home_rate','loss_valid_rate',
                            'marginal_valid','marginal_successes','marginal_rate'])
            for row in table:
                writer.writerow([row['model_id'],row['condition_id'],row['kind'],row['target_only'],row['pairs'],
                                 row['home_success_pairs'],row['retained_success'],row['gain'],row['loss'],
                                 row['both_fail'],
                                 '' if row['loss_home_rate'] is None else row['loss_home_rate'],
                                 '' if row['loss_valid_rate'] is None else row['loss_valid_rate'],
                                 row['marginal_valid'],row['marginal_successes'],
                                 '' if row['marginal_rate'] is None else row['marginal_rate']])
        rank={'schema':'post-n9-rank-and-coincidence-v1','research_track':'L1','source':args.run,
              'audit_identity':payload['identity'],'candidates':candidates,
              'budget':args.budget,'max_per_cell':args.max_per_cell,'coincidence':coincidence,
              'rank_stability':stability,
              'limits':'Descriptive comparison at one budget; no claim that conditional failures are uniquely spatial.'}
        (destination/'RANK_STABILITY.json').write_text(json.dumps(rank,indent=1,ensure_ascii=False)+'\n',encoding='utf-8')
        trace_lines=['# Trace diagnostics sample (P0)','',
                     f"- conditions: {', '.join(traces['conditions'])}",
                     f"- per class limit: {traces['per_class_limit']}","",
                     '| model | condition | class | reset | success | final_dxy | final_yaw_deg | trace |',
                     '|---|---|---|---:|---|---:|---:|---|']
        for row in traces['sample']:
            trace_lines.append(f"| {row['model_id']} | {row['condition_id']} | {row['class']} | {row['reset_seed']} "
                               f"| {row['success']} | {row['final_dxy']:.4f} "
                               f"| {row['final_yaw_error_deg']:.2f} | {row['trace']} |")
        trace_lines += ['',f"empty classes: {traces['empty_classes'] or 'none'}", '',
                        traces['unobservable'],'']
        (destination/'TRACE_DIAGNOSTICS.md').write_text('\n'.join(trace_lines),encoding='utf-8')
        decision=['# Method decision evidence (computed by n9-audit)','',
                  'Decision itself remains UNRESOLVED for the analyst; this file carries the computed comparison.','',
                  f"- audit identity: `{payload['identity']}`",
                  f"- report: `{payload['final_report']}` (input hash entries {payload['input_hash_entries']};"
                  f" output hashes verified {payload['output_hashes_verified']})",
                  f"- cells reconciled: {payload['cells']}; episode rows: {len(payload['records'])}",'',
                  '## Allocation comparison at one budget','',
                  f"- balanced: {coincidence['quota_vectors']['balanced']}",
                  f"- raw shifted-failure: {coincidence['quota_vectors']['raw_failure']}",
                  f"- paired risk: {coincidence['quota_vectors']['paired_risk']}",
                  f"- distinct allocations: {coincidence['distinct_allocations']};"
                  f" paired equals raw: {coincidence['paired_equals_raw']}",'',
                  '## Rank stability','',
                  f"- blocks {stability['blocks']} x {stability['block_size']} resets, {stability['replicates']} replicates",
                  f"- paired equals raw in {stability['paired_equals_raw_frequency']:.3f} of replicates",
                  f"- top-condition frequency: "
                  + json.dumps({rule: info['top_condition_frequency'] for rule, info in stability['rules'].items()}),'',
                  '## Training support','',f"- cited audit: {support['source']}",'',
                  '## Reading','',
                  '- If the three rules coincide, do not launch a nominally different training arm.',
                  '- If paired metrics do not distinguish from raw failure, keep the simpler rule.',
                  '- If neither holds, the paired component survives to the P1 diagnostic and P2 pilot.',
                  '- Decision: UNRESOLVED (analyst writes the final choice with its reasons).','']
        (destination/'METHOD_DECISION.md').write_text('\n'.join(decision),encoding='utf-8')
        result=payload
    elif args.command=='prepare-repeat':
        from research.generalization import repeatability as rep
        result=rep.prepare_run(read_json(args.config))
    elif args.command=='prepare-selection':
        from research.generalization.selection_pilot import compile_pilot_plan
        occupied=read_json(args.occupied) if args.occupied else ()
        result=compile_pilot_plan(read_json(args.config),occupied)
    elif args.command=='pairing-increment':
        from pathlib import Path as _Path
        from research.generalization import pairing_increment as pairing
        result=pairing.execute(args.run,str(_Path(args.final_report).parent),args.out_dir)
        decision=result['decision']
        result={'schema':'l1-pairing-increment-run-summary-v1','out_dir':str(result['out_dir']),
                'binding_digest':result['binding_digest'],'verdict':decision['verdict'],
                'verdict_reason':decision['verdict_reason'],
                'd_raw_attempts':decision['full_sample']['d_raw_attempts'],
                'd_pairing_attempts':decision['full_sample']['d_pairing_attempts'],
                'deletion_passes':decision['deletion_passes'],
                'unsupported_deletions':decision['unsupported_deletions'],
                'q_star_cw':decision['q_star_cw'],'q_raw_rw':decision['q_raw_rw'],
                'runtime_seconds':decision['runtime_seconds'],'execution_enabled':False,
                'note':'see DECISION.json and PAIRING_INCREMENT_DECISION.md inside out_dir'}
    elif args.command=='repeat-analysis':
        from research.generalization import repeatability as rep
        payload=rep.repeat_analysis(args.run,args.n9_run,read_json(args.config))
        destination=ROOT/args.out_dir;destination.mkdir(parents=True,exist_ok=True)
        with (destination/'REPEAT_HOME_TRANSITIONS.csv').open('w',newline='',encoding='utf-8') as handle:
            csv.writer(handle).writerows(rep.repeat_csv_rows(payload))
        draft=read_json(args.config)
        (destination/'NOISE_VS_SHIFT_DIAGNOSTIC.md').write_text(rep.repeat_diagnostics_markdown(payload,draft),encoding='utf-8')
        result=payload
    elif args.command=='import-outcomes':
        from research.generalization.adapters import import_development_outcomes
        result=import_development_outcomes(args.run,args.config,args.model)
    elif args.command=='import-collection':
        from research.generalization.adapters import import_collection
        design=validate_design(read_json(args.design))
        result=import_collection(args.collection,args.cohort,design['candidate_pool'],args.purpose,
                                 design['seed_windows']['collection'] if args.purpose=='new_cohort' else None)
    elif args.command=='prepare-bundle':
        from research.generalization.adapters import make_bundle
        design=validate_design(read_json(args.design));normalization=design['normalization_source']
        result=make_bundle(read_json(args.collection_receipt),normalization['identity'],
                           normalization['sha256'],args.directory)
    elif args.command=='prepare-training':
        from research.generalization.adapters import training_request
        from research.generalization.contracts import select_members
        design=validate_design(read_json(args.design));collection=read_json(args.collection_receipt)
        bundle_receipt=read_json(args.bundle_receipt)
        if bundle_receipt['import_digest']!=digest(collection):raise ValueError('bundle/collection receipt identity differs')
        if args.optimizer_seed not in design['optimizer_seeds'] or args.allocation not in design['allocations']:
            raise ValueError('unregistered optimizer seed or allocation')
        if args.hours>design['proposed_limits']['total_active_hours_cap']:raise ValueError('job exceeds proposed overall cap')
        selected=select_members(collection['catalog'],design,collection['cohort'],args.allocation)
        result=training_request(bundle_receipt,selected,args.optimizer_seed,design['updates'],args.hours,args.run_path)
    else:
        data=read_json(args.input);design=validate_design(read_json(args.design))
        if data.get('design_digest')!=digest(design) or data.get('split')!='development':
            raise ValueError('pilot summary must bind the frozen design and development split')
        window=design['seed_windows']['development']
        if any(not window[0]<=r['reset_seed']<=window[1] for r in data['records']):
            raise ValueError('analysis resets are outside the registered window')
        full=[r['id'] for r in design['evaluation_conditions']]
        methods=design['analysis']['primary_contrast']
        resets=range(window[0],window[0]+design['resets_per_condition'])
        summarize(data['records'],design['cohorts'],design['optimizer_seeds'],full,
                  methods['baseline'],methods['candidate'],expected_resets=resets)
        selected=design['analysis']['primary_conditions'] if args.endpoint=='shifted' else ['home']
        result=summarize([r for r in data['records'] if r['condition'] in selected],
                         design['cohorts'],design['optimizer_seeds'],selected,
                         methods['baseline'],methods['candidate'],expected_resets=resets)
        result['endpoint']=args.endpoint;result['design_digest']=digest(design)
        result['input_evidence']='SYNTHETIC' if data.get('synthetic') is True else 'DEVELOPMENT_INPUT_NOT_REPLAY_VERIFIED'
    result['research_track']='L1'
    write_new(args.out,result)
    print(json.dumps({'output':args.out,'schema':result.get('schema'),'status':result.get('status',result.get('verdict',result.get('evidence_level'))),
                      'execution_enabled':False},indent=2))
    return 0


if __name__=='__main__':raise SystemExit(main())
