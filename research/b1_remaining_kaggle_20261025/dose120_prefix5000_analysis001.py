"""Original fixed-prefix monitor, with local acceptance distinct from commitment."""
import hashlib
import json
from pathlib import Path
import tarfile
from research.b1_remaining_kaggle_20261025.dose120_prefix4000_analysis001 import compute as previous
from research.b1_remaining_kaggle_20261025.archive_retention import binding,digest

ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/'.runtime/b1_remaining_kaggle_20261025/formal_batch001'
OUT=ROOT/'reports/b1_remaining_kaggle_20261025/dose120_prefix5000_analysis001'

def compute():
    prior=previous();sources={}
    def read(path):
        raw=path.read_bytes();sources[path.relative_to(ROOT).as_posix()]=hashlib.sha256(raw).hexdigest()
        return json.loads(raw)
    controller=read(BASE/'controller.json')
    final={};units=[]
    for index,dose in ((5,30),(16,120)):
        folder=BASE/f'unit{index:03d}';receipt_path=folder/'export/B1_PREDECESSOR_ACCEPTANCE.json'
        receipt=read(receipt_path);host=read(folder/'lifecycle/HOST_ACCEPTANCE.json')
        source=read(folder/'lifecycle/SOURCE.json');submission=read(folder/'lifecycle/SUBMISSION.json')
        terminal_provider=read(folder/'lifecycle/TERMINAL.json')
        expected=dict(id=f'dose{dose}_seed886102',dose=dose,seed=886102)
        assert receipt['status']=='KAGGLE_SEGMENT_FULL_STATE_ACCEPTED_NOT_CAMPAIGN_ADMISSION'
        assert receipt['provider_artifact_verified'] is True and receipt['unit']['model']==expected
        assert receipt['unit']['end_step']==receipt['cumulative_model_step']==5000
        assert digest(receipt)==host['receipt_sha256']
        assert sources[receipt_path.relative_to(ROOT).as_posix()]==host['receipt_file_sha256']
        assert receipt['runtime_revision_sha256']==controller['runtime_revision_sha256']
        for key in ('kernel_id','version','ref'):
            assert receipt['provider'][key]==source[key]==submission[key]
        assert source['source_verified'] is True
        assert source['notebook_sha256']==receipt['provider']['notebook_sha256']
        assert terminal_provider['status']=='COMPLETE'
        assert terminal_provider['kernel_id']==source['kernel_id'] and terminal_provider['version']==source['version']
        archive=Path(host['archive']).resolve();archive.relative_to(folder.resolve());listing=read(archive.with_name('ARCHIVE.json'))
        assert listing['sha256']==host['archive_sha256']==receipt['archive_sha256']
        assert archive.stat().st_size==listing['bytes']==receipt['archive_bytes']
        assert listing['members']['result/state.pt']==receipt['capsule_sha256']==host['capsule_sha256']
        hashes={}
        with tarfile.open(archive,'r:') as tar:
            def member(name):
                m=tar.getmember(name);assert m.isfile() and m.size<5000000
                raw=tar.extractfile(m).read();h=hashlib.sha256(raw).hexdigest()
                assert h==listing['members'][name];hashes[name]=h;return raw
            terminal=json.loads(member('result/TERMINAL.json'))
            events=[json.loads(x) for x in member('result/EVENTS.jsonl').splitlines() if x]
        assert terminal['identity']==receipt['identity'] and terminal['unit']==receipt['unit']
        assert terminal['capsule']['sha256']==receipt['capsule_sha256']
        history=terminal['validation_history'];assert [r['step'] for r in history]==[0,1000,2000,3000,4000,5000]
        assert [r['l1'] for r in history[:-1]]==[r[f'seed886102_dose{dose}'] for r in prior['rows']]
        final[dose]=history[-1]['l1']
        starts=[r for r in events if r['event']=='UPDATE_STARTED'];ends=[r for r in events if r['event']=='UPDATE_RETURNED']
        assert len(starts)==len(ends)==terminal['update_returns']==1000
        committed=any(r['index']==index for r in controller['committed_units'])
        bound=binding(index,require_archive=False) if committed else None
        units.append(dict(index=index,model=expected,commit_status='CONTROLLER_COMMITTED' if committed else 'HOST_ACCEPTED_CONTROLLER_PENDING',
            archive=archive.relative_to(ROOT).as_posix(),archive_sha256=receipt['archive_sha256'],capsule_sha256=receipt['capsule_sha256'],
            small_member_sha256=hashes,committed_binding=bound,
            timing=dict(worker_s=terminal['elapsed_s'],update_loop_s=ends[-1]['elapsed_s']-starts[0]['elapsed_s'],
                setup_s=read(archive.parent/'setup/CHILD_EXIT.json')['elapsed_seconds'],host_transfer_s=None)))
    old=read(ROOT/'reports/b1_remaining_kaggle_20261025/SEED886102_PREFIX_ANALYSIS_001.json')
    old30=read(ROOT/'reports/b1_remaining_kaggle_20261025/HISTORICAL_DOSE30_CURVE_002.json')
    a=next(r['l1'] for r in old30['historical_validation_history'] if r['step']==5000)
    b=next((r['l1'] for r in old.get('historical_dose120',{}).get('validation_history',[]) if r['step']==5000),None)
    rows=prior['rows']+[dict(step=5000,seed886101_dose30=a,seed886101_dose120=b,
        seed886102_dose30=final[30],seed886102_dose120=final[120],
        new_seed_dose120_minus_dose30=final[120]-final[30],new_seed_dose120_relative_difference=final[120]/final[30]-1,
        historical_dose120_minus_dose30=None if b is None else b-a,same_dose120_new_minus_old=None if b is None else final[120]-b)]
    committed_updates=sum(1000 for r in controller['committed_units'] if not r['unit_id'].endswith('/initial0'))
    return dict(status='FIXED_PREFIX5000_LOCAL_ACCEPTANCE_MONITOR_NOT_NATIVE',rows=rows,
        early_original_evidence=prior,new_step5000_units=units,source_sha256=sources,
        progress=dict(local_accepted_remaining_campaign_updates=15000,controller_committed_updates=committed_updates,
            controller_next_index=controller['next_index'],unit016_committed=units[1]['commit_status']=='CONTROLLER_COMMITTED',
            historical_completed_updates_excluded=20000,cloud_complete_updates_reported_by_root=16000,cloud_complete_is_not_host_acceptance=True),
        dose120_lower_points=sum(r['new_seed_dose120_minus_dose30']<0 for r in rows[1:]),
        historical_dose120_lower_points=sum(r['historical_dose120_minus_dose30'] is not None and r['historical_dose120_minus_dose30']<0 for r in rows[1:]),
        fixed_post_initial_points=5,new_native_episodes=0,
        new_dose120_4000_to5000_relative_change=final[120]/rows[-2]['seed886102_dose120']-1,
        new_dose30_4000_to5000_relative_change=final[30]/rows[-2]['seed886102_dose30']-1,
        evidence_scope='24 small terminal/event members freshly checked through original prefix; full archive/state hashes inherited, no model load or large archive rehash.',
        limitations=['Six fixed points per curve, including initialization; repeated monitoring, not independent trials.']+prior['limitations'][1:])

def render(r):
    p=r['progress'];lines=['# B1 dose120: fixed0–5000 monitor prefix','',
        f"Local accepted updates: **{p['local_accepted_remaining_campaign_updates']}**; original controller committed: **{p['controller_committed_updates']}**, next_index={p['controller_next_index']}. Historical20000 updates are separate. Root reports16000 cloud-COMPLETE updates; the extra1000 are not counted as accepted in this fixed-prefix analysis. Unit016 status: {'committed' if p['unit016_committed'] else 'host accepted, controller pending'}. This is an observation snapshot, not a controller mutation.",'',
        '| Step | Old seed886101 dose30 | Old seed886101 dose120 | New seed886102 dose30 | New seed886102 dose120 | New dose120 relative to30 |',
        '|---:|---:|---:|---:|---:|---:|']
    for row in r['rows']:
        vals=['MISSING' if row[k] is None else f'{row[k]:.9f}' for k in ('seed886101_dose30','seed886101_dose120','seed886102_dose30','seed886102_dose120')]
        lines.append('| '+str(row['step'])+' | '+' | '.join(vals)+f" | {row['new_seed_dose120_relative_difference']:+.2%} |")
    lines+=['',f"New-seed dose120 is lower at{r['dose120_lower_points']}/5 fixed post-initial points; historical seed dose120 is lower at{r['historical_dose120_lower_points']}/5. From4000 to5000, new dose120 loss changes{r['new_dose120_4000_to5000_relative_change']:+.2%}, while dose30 changes{r['new_dose30_4000_to5000_relative_change']:+.2%}. These changes retain the dose30 spike at step5000; the cross-dose gap must not be attributed only to dose120 improvement. All fixed points, equality at initialization and adverse orderings are retained. No minimum-loss checkpoint is selected.",'',
        'This comparison concerns nine historical monitoring episodes with four fixed anchors each,16-step chunks and four normalized action channels. Masked L1 denominator is non-padding tokens times four channels. Repeated checkpoints are dependent observations, not additional seeds or independent samples. No per-episode uncertainty or statistical significance is estimated.', '',
        'Same-seed comparisons hold nominal optimizer seed, recipe, monitoring and update count fixed but change trajectory content/coverage and exposure per trajectory together with dose. Historical comparisons also change runtime/provider and continuous versus segmented execution. These curves cannot isolate a data-quantity or seed causal effect. Native episodes from this analysis=0; historical dose30 seed886101 failed240-control episode is preserved. Grasp, lift, placement and generalization remain unestablished.', '',
        'Preserve fixed-final10000 and the original six-model paired evaluation. The additional fixed point may revise the descriptive early ordering; it does not justify dose/checkpoint selection, altered seeds, extra budget or a closed-loop claim. Controller completion and resource release remain root responsibilities.', '',
        '| Unit | Update loop s | Worker s | Setup s | Acceptance |','|---:|---:|---:|---:|---|']
    for u in r['new_step5000_units']:
        t=u['timing'];lines.append(f"| {u['index']:03d} | {t['update_loop_s']:.3f} | {t['worker_s']:.3f} | {t['setup_s']:.3f} | {u['commit_status']} |")
    lines+=['','Update time is nested within worker time; setup is not pure transfer. Host-transfer duration remains UNKNOWN. JSON retains all earlier timing/evidence and exact new member hashes. No state/model/cache restoration or provider operation occurred.', '',
        'Reproduce with `python -B -m research.b1_remaining_kaggle_20261025.dose120_prefix5000_analysis001`. The entrypoint requires two identical computations and writes this new report only. A later controller change may legitimately change progress fields; the scientific fixed-point values remain source-bound.']
    last=r['rows'][-1]
    lines += ['', f"At fixed5000, new dose120 exceeds historical dose120 by {last['same_dose120_new_minus_old']:.9f} ({last['seed886102_dose120']/last['seed886101_dose120']-1:+.2%}). Both new-dose curves worsen from4000 to5000; dose120's relative advantage does not mean either curve improved at this step. Historical dose120 is worse than historical dose30 at5000. Thus the five-point new-seed ordering is not a stable cross-seed dose effect. Optimization variability and data coverage/exposure effects remain unresolved."]
    return '\n'.join(lines)+'\n'

if __name__=='__main__':
    result=compute();assert result==compute(),'Evidence changed during recomputation'
    OUT.mkdir(exist_ok=False)
    (OUT/'ANALYSIS.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')
    (OUT/'ANALYSIS.md').write_text(render(result),encoding='utf8')
    print(json.dumps(dict(rows=result['rows'],progress=result['progress'],lower_points=result['dose120_lower_points'])))
