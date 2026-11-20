"""Retain the compact, durably checked A2 analysis and render its closeout."""

import argparse
from datetime import datetime, timezone
import json
import os

import operate_a1_archive as archive
import operate_cloud_audit as audit


def interval(value):
    if value['lower'] is None:
        return 'Undefined'
    bounds = f"[{100*value['lower']:+.2f}, {100*value['upper']:+.2f}] pp"
    return bounds if value.get('point') is None else f"{100*value['point']:+.2f} pp"


def report_text(result, cost, verification):
    statistics = result['statistics']
    admission = result['predictor_admission']
    bootstrap = statistics['bootstrap']
    lines = [
        '# Fixed-clock paired plan replacement in native PushT', '',
        'We compared complete new-prefix commitment, completion of the old tail, and replacement of only the first action. '
        'Both fixed FTE heads started each treatment from the same saved state and continued at the same absolute query clock. '
        'The prospective design assigned 32 physical initial states to eight fixed time and age strata. The six age-one to age-three '
        'strata defined the primary estimand. Age five was diagnostic.', '',
        'Native task success required the original simultaneous position and orientation thresholds within 1,000 controls. '
        'A physical root contributes one paired result with equal weights for the two heads. The analysis gives equal weight to '
        'the six primary strata and preserves planned denominators when a parent does not reach its cut or a branch is unresolved.', '',
        '| Contrast | Identification result | Stratified root bootstrap interval |',
        '|---|---:|---:|',
    ]
    for title, key in (('Complete new prefix minus old tail', 'primary'),
                       ('Complete new prefix minus first action', 'sequence_vs_first')):
        uncertainty = bootstrap['contrasts'].get(key, {'lower':None})
        lines.append(f"| {title} | {interval(statistics['contrasts'][key])} | {interval(uncertainty)} |")
    lines.extend(['', '| Epoch | Old-plan age | Planned roots | Eligible | Excluded | Eligibility unknown | Branch dispositions |',
                  '|---:|---:|---:|---:|---:|---:|---|'])
    for row in statistics['strata']:
        counts = row['root_eligibility']
        dispositions = ', '.join(f'{name} {number}' for name, number in row['branch_dispositions'].items())
        lines.append(f"| {row['nominal_time_epoch']} | {row['old_age']} | {row['planned_roots']} | "
                     f"{counts['eligible']} | {counts['excluded']} | {counts['eligibility_unknown']} | {dispositions} |")
    outcomes = result['branch_dispositions']
    observed = ', '.join(f'{name.lower().replace("_", " ")} {count}' for name, count in sorted(outcomes.items()))
    labels = admission['root_label_counts']
    lines.extend(['', f"The experiment planned {result['planned_head_cuts']} head cuts and {result['planned_branch_cells']} branch cells. "
        f"The native journals identify {result['observed_normalized_cuts']} cut dispositions and {result['observed_normalized_branch_cells']} "
        f"branch dispositions ({observed}). The primary contrast has {labels.get('positive',0)} positive, "
        f"{labels.get('negative',0)} negative, {labels.get('tie',0)} tied, and {labels.get('unknown',0)} unresolved labels among "
        f"{admission['eligible_primary_roots']} eligible physical roots.", ''])
    if admission['failed_conditions']:
        conditions = ', '.join(name.replace('_', ' ') for name in admission['failed_conditions'])
        lines.append(f'The registered label support gate closed this version before predictor training. The failed conditions were {conditions}.')
    else:
        lines.append('The registered label support gate admits predictor preparation. The user requested a pause after A2, so predictor training awaits resumption.')
    counts=cost['counts'];pose=result['pose_diagnostics']
    lines.extend(['', f"The eight Kaggle shards consumed {counts['controls']:,} controls, {counts['physics_steps']:,} physics steps, "
        f"and {counts['active_queries']:,} policy queries in {cost['active_seconds']:.1f} active seconds. "
        'The cloud CPU analysis reused the original archives and generated zero new policy queries, controls, or training updates.', '',
        f"The projected post-step poses disagreed with a native terminal flag in {pose['native_flag_disagreements']} recorded samples. "
        'The outcome analysis uses the native flags. The archive preserves projected position and orientation timing, first observed '
        'integration divergence, first-action differences, and action increments for each observed branch.', '',
        'The test covers two fixed heads, one PushT context, selected elapsed-control strata, and a finite prospective sample. '
        'Historical physical separation is limited to the directly comparable states and the declared conditional exclusions. '
        'The source G03/G04 observations do not establish the missing full physical states. A native hold action was outside the qualified scope. '
        'The pilot estimates paired variation and label support. Independent confirmation is required for generalization claims.', '',
        f"The final analysis archive passed cloud full-byte SHA-256 readback and independent Drive metadata verification. "
        f"Drive file `{verification['durable']['file_id']}` contains {verification['durable']['bytes']:,} bytes. "
        '[Costs and source archives](COST_REPORT.json) · [Scientific results](FINAL_ANALYSIS.json) · [Archive verification](VERIFICATION.json)', ''])
    return '\n'.join(lines)


def finish(qualification=False):
    folder='scoped_analysis_probe_cpu_001' if qualification else 'scoped_analysis_cpu_001'
    audit.configure(audit.TASK/f'plans/20261112_ab_a_next/{folder}')
    archive.FOLDER=audit.FOLDER/'ci_publisher'
    with audit.writer():
        result_path=audit.TASK/f'reports/ab_a_next/{folder}'
        if (result_path/'VERIFICATION.json').exists():
            return audit.read(result_path/'VERIFICATION.json')
        accepted=audit.read(archive.FOLDER/'ACCEPTANCE.json')
        readback=audit.read(audit.FOLDER/'READBACK.json')
        receipt=accepted['receipt'];source=receipt['archive'];uploaded=receipt['uploaded']
        if (receipt['status']!='FULL_BYTE_SHA256_PASS' or uploaded['provider_readback']!='FULL_BYTE_SHA256_PASS'
                or receipt['run_id']!=audit.RUN or source!=readback['archive'] or not accepted['temporary_secret_removed']):
            raise ValueError('Matching full-byte archive receipt required')
        publisher,_,_=archive.modules()
        os.environ.setdefault('AB_A_DRIVE_PROXY','http://127.0.0.1:1089')
        with publisher.drive_session().request('GET','https://www.googleapis.com/drive/v3/files/'+uploaded['file_id'],
                params={'fields':'id,name,size,trashed,parents,appProperties'}) as response:
            metadata=response.json()
        if (metadata['id']!=uploaded['file_id'] or metadata['name']!=source['name'] or metadata['trashed']
                or int(metadata['size'])!=source['bytes'] or metadata['appProperties']['sha256']!=source['sha256']
                or metadata['appProperties']['run_id']!=audit.RUN
                or audit.proposal()['durable_destination']['folder_id'] not in metadata['parents']):
            raise ValueError('Independent Drive object identity differs')
        attempt=audit.read(archive.FOLDER/'TRANSFER_ATTEMPT.json')
        secrets=json.loads(archive.command('gh','secret','list','--repo',archive.REPO,'--json','name'))
        if any(r['name']==attempt['secret'] for r in secrets):
            raise ValueError('Temporary transaction credential remains')
        complete=readback['audit_status']=='CPU_COMPUTED_DURABLE_UPLOAD_PENDING'
        result_path.mkdir(parents=True,exist_ok=True)
        names=audit.proposal()['compact_result_names']
        files=[audit.FOLDER/'READBACK.json',archive.FOLDER/'ACCEPTANCE.json']
        files.extend(audit.FOLDER/name for name in names if (audit.FOLDER/name).is_file())
        for original in files:
            body=original.read_bytes();target=result_path/original.name
            if target.exists():
                if target.read_bytes()!=body:raise ValueError('Existing compact evidence differs')
            else:
                with target.open('xb') as stream:stream.write(body)
        status=('SCOPED_A2_ANALYSIS_INPUT_AND_DURABILITY_PASS' if qualification else
                'SCOPED_A2_ANALYSIS_AND_DURABILITY_PASS') if complete else 'CPU_ANALYSIS_PARTIAL_DURABLY_RETAINED'
        verification=dict(status=status,run_id=audit.RUN,observed_utc=datetime.now(timezone.utc).isoformat(),
            compute=readback['compute'],publisher=accepted['publisher'],host_compact_bytes=readback['host_download_bytes'],
            durable=dict(name=source['name'],bytes=source['bytes'],sha256=source['sha256'],file_id=uploaded['file_id'],
                         provider_readback='FULL_BYTE_SHA256_PASS'),independent_drive_metadata_match=True,
            temporary_secret_removed=True,automatic_replay=False)
        if complete and not qualification:
            results=audit.read(result_path/'FINAL_ANALYSIS.json');cost=audit.read(result_path/'COST_REPORT.json')
            text=report_text(results,cost,verification)
            document=result_path/'REPORT.md'
            if document.exists() and document.read_text(encoding='utf-8')!=text:
                raise ValueError('Existing result report differs from the accepted archive')
            if not document.exists():document.write_text(text,encoding='utf-8')
            verification['predictor_admission']=results['predictor_admission']['status']
        audit.write(result_path/'VERIFICATION.json',verification)
        return verification


def closeout_evidence():
    """Create the requested final receipt, limitations, and evidence index after acceptance."""
    root=audit.TASK/'reports/ab_a_next'
    path=root/'scoped_analysis_cpu_001'
    verification=audit.read(path/'VERIFICATION.json')
    result=audit.read(path/'FINAL_ANALYSIS.json')
    cost=audit.read(path/'COST_REPORT.json')
    pause=audit.read(root/'PAUSE_AFTER_CURRENT_A2_001.json')
    if (verification['status']!='SCOPED_A2_ANALYSIS_AND_DURABILITY_PASS'
         or verification['durable']['provider_readback']!='FULL_BYTE_SHA256_PASS'
         or pause['stop_before_A3'] is not True or result['planned_roots']!=32):
        raise ValueError('Accepted 32-root A2 analysis and user pause boundary required')
    originals=[]
    for number in range(1,9):
        parent=root/f'scoped_pilot_s{number:02d}'/'VERIFICATION.json'
        receipt=audit.read(parent)
        if (receipt['shard']!=number or receipt['durable']['provider_readback']!='FULL_BYTE_SHA256_PASS'
            or cost['archives'][number-1]['archive']!=receipt['durable']):
            raise ValueError('Original Drive evidence no longer matches the final aggregate')
        originals.append(dict(shard=number,compute=receipt['compute'],drive=receipt['durable'],
                              compact_verification=parent.relative_to(audit.TASK).as_posix()))
    limitations=path/'LIMITATIONS.md'
    text=("# Limitations\n\n"
          "The registered estimand uses six time and age strata in one native PushT context. Two fixed FTE heads share each "
          "physical root. Inferences apply to the tested roots, heads, intervention, and fixed query clock. The finite sample "
          "limits precision, especially when parent success or invalid initial states leave few eligible roots in a stratum.\n\n"
          "Historical physical separation covers 104 directly comparable native states. The G03/G04 observation "
          "reconstructions are conservative exclusions with conditional physical interpretation. Unknown cells, refusals, "
          "timeouts, and unavailable parent cuts retain their registered dispositions.\n\n"
          "Pose threshold diagnostics project the recorded post-step free-joint coordinates. MuJoCo's cached site transforms "
          "used by the original native success predicate can differ near a boundary. The original native success flag determines "
          "the primary endpoint. No hold-action baseline, independent task, or new policy family was evaluated in this stage.\n\n"
          "The user requested a pause after A2. Any predictor preparation or development comparison awaits a new instruction "
          "and the applicable frozen scientific gate.\n")
    if limitations.exists() and limitations.read_text(encoding='utf-8')!=text:
        raise ValueError('Immutable limitations text differs')
    if not limitations.exists():limitations.write_text(text,encoding='utf-8')
    index=dict(scientific_plan_binding=result['scientific_plan_binding'],originals=originals,
        aggregate=dict(compute=verification['compute'],drive=verification['durable']),
        compact_files=[dict(name=name,bytes=(path/name).stat().st_size,sha256=audit.sha((path/name).read_bytes()))
                       for name in ('FINAL_ANALYSIS.json','COST_REPORT.json','REPORT.md','LIMITATIONS.md','VERIFICATION.json')],
        large_raw_data_in_cloud=True,automatic_replay=False)
    audit.write(path/'EVIDENCE_INDEX.json',index)
    receipt=dict(status='A2_CLOSED_USER_PAUSE_BEFORE_A3',plan_binding=result['scientific_plan_binding'],
        aggregate_archive=verification['durable'],source_shards=len(originals),planned_physical_roots=32,
        disposition=result['predictor_admission']['status'],fit_or_deployment_run_created=False,
        verified_drive_bytes=sum(item['drive']['bytes'] for item in originals)+verification['durable']['bytes'],
        evidence_index=dict(name='EVIDENCE_INDEX.json',sha256=audit.sha((path/'EVIDENCE_INDEX.json').read_bytes())),
        explicit_resume_required=True,automatic_replay=False)
    audit.write(path/'FINAL_RECEIPT.json',receipt)
    return receipt


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    modes=parser.add_mutually_exclusive_group()
    modes.add_argument('--qualify',action='store_true')
    modes.add_argument('--closeout-evidence',action='store_true')
    args=parser.parse_args()
    print(json.dumps(closeout_evidence() if args.closeout_evidence else finish(args.qualify),allow_nan=False))
