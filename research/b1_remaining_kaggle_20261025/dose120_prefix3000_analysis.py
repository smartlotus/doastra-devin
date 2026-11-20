"""Read fixed accepted dose120 step0..3000 and matched early monitor comparators."""
import hashlib
import json
import tarfile
from pathlib import Path
from research.b1_remaining_kaggle_20261025.archive_retention import binding, digest

ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/'.runtime/b1_remaining_kaggle_20261025/formal_batch001'
OUT=ROOT/'reports/b1_remaining_kaggle_20261025/DOSE120_PREFIX3000_ANALYSIS_001'


def compute():
    sources={}
    def read(path):
        raw=Path(path).read_bytes();sources[str(Path(path).relative_to(ROOT))]=hashlib.sha256(raw).hexdigest()
        return json.loads(raw)
    historical=read(ROOT/'reports/b1_remaining_kaggle_20261025/SEED886102_PREFIX_ANALYSIS_001.json')
    old30=read(ROOT/'reports/b1_remaining_kaggle_20261025/HISTORICAL_DOSE30_CURVE_002.json')
    contract_path=ROOT/'.runtime/b1_remaining_kaggle_20261025/original_inputs001/cubeplace_contract.json'
    contract=read(contract_path)
    assert sources[str(contract_path.relative_to(ROOT))]==historical['original_contract']['sha256']
    units=[];curves={}
    for index in (0,1,2,3,11,12,13,14):
        bound=binding(index,require_archive=False)
        folder=BASE/f'unit{index:03d}'
        acceptance=read(folder/'lifecycle/HOST_ACCEPTANCE.json')
        archive=ROOT/bound['archive'];listing=read(archive.parent/'ARCHIVE.json')
        assert listing['sha256']==bound['sha256']==acceptance['archive_sha256']
        assert listing['bytes']==archive.stat().st_size
        hashes={}
        with tarfile.open(archive) as tar:
            def member(name):
                entry=tar.getmember(name);assert entry.isfile() and entry.size<4000000
                raw=tar.extractfile(entry).read();h=hashlib.sha256(raw).hexdigest()
                assert h==listing['members'][name];hashes[name]=h;return raw
            terminal=json.loads(member('result/TERMINAL.json'))
            events=[json.loads(row) for row in member('result/EVENTS.jsonl').splitlines() if row]
        spec=terminal['unit'];expected_dose=30 if index<4 else 120
        assert spec['model']==dict(id=f'dose{expected_dose}_seed886102',dose=expected_dose,seed=886102)
        assert spec['end_step']==((index if index<4 else index-11)*1000)
        assert terminal['capsule']['sha256']==acceptance['capsule_sha256']
        previous=curves.get(expected_dose,[])
        assert terminal['validation_history'][:len(previous)]==previous
        curves[expected_dose]=terminal['validation_history']
        returned=[e for e in events if e['event']=='UPDATE_RETURNED']
        started=[e for e in events if e['event']=='UPDATE_STARTED']
        assert len(returned)==terminal['update_returns']==spec['optimizer_updates']
        assert len(returned)==(0 if index in (0,11) else 1000)
        timing=dict(worker_s=terminal['elapsed_s'],
            update_loop_s=returned[-1]['elapsed_s']-started[0]['elapsed_s'] if returned else 0,
            setup_s=read(archive.parent/'setup/CHILD_EXIT.json')['elapsed_seconds'],host_transfer_s=None)
        units.append(dict(index=index,unit=spec,small_member_sha256=hashes,acceptance_binding=bound,timing=timing))
    for history in curves.values():assert [v['step'] for v in history]==[0,1000,2000,3000]
    old120=historical.get('historical_dose120',{}).get('validation_history',[])
    old120={r['step']:r['l1'] for r in old120}
    old30={r['step']:r['l1'] for r in old30['historical_validation_history']}
    rows=[]
    for i,step in enumerate((0,1000,2000,3000)):
        new30=curves[30][i]['l1'];new120=curves[120][i]['l1']
        rows.append(dict(step=step,seed886101_dose30=old30[step],seed886101_dose120=old120.get(step),
            seed886102_dose30=new30,seed886102_dose120=new120,
            new_seed_dose120_minus_dose30=new120-new30,
            new_seed_dose120_relative_difference=new120/new30-1,
            historical_dose120_minus_dose30=None if step not in old120 else old120[step]-old30[step],
            same_dose120_new_minus_old=None if step not in old120 else new120-old120[step]))
    return dict(status='FIXED_ACCEPTED_DOSE120_PREFIX3000_MONITOR_ANALYSIS',rows=rows,units=units,
        source_sha256=sources,new_dose120_updates=3000,new_native_episodes=0,
        fixed_post_initial_points=3,
        dose120_lower_all_three_points=all(row['new_seed_dose120_minus_dose30']<0 for row in rows[1:]),
        dose120_lower_point_count=sum(row['new_seed_dose120_minus_dose30']<0 for row in rows[1:]),
        historical_dose120_lower_point_count=sum(row['historical_dose120_minus_dose30'] is not None and row['historical_dose120_minus_dose30']<0 for row in rows[1:]),
        dose120_relative_reduction=1-rows[-1]['seed886102_dose120']/rows[0]['seed886102_dose120'],
        new_seed_step3000_dose120_relative_difference=rows[-1]['seed886102_dose120']/rows[-1]['seed886102_dose30']-1,
        historical_tier='Existing verified historical small reports; no fresh checkpoint/provider verification',
        metric=dict(training_doses=[30,120],monitoring_episodes=len(contract['data']['validation_ids']),
            anchors_per_episode=4,chunk_steps=16,channels=4,denominator='non-padding tokens times four normalized action channels',
            role=contract['validation_source_and_role'],recipe=contract['recipe']),
        verification='Sixteen selected small tar members freshly hashed; original committed source/release/acceptance identity validated without state loads or large archive rehash.',
        limitations=['Four fixed points per new-dose curve, one new optimizer seed; no independent confirmation or per-episode uncertainty.',
            'Same-seed dose comparison holds nominal seed/recipe/monitor fixed, but changes data composition and effective exposure per trajectory; no pure cardinality causal claim.',
            'Historical seed comparison additionally changes runtime/provider/continuous-versus-segmented execution; seed variance is not identified.',
            'No new closed-loop behavior, no checkpoint selection, no altered final10000 schedule or extra budget.',
            'Historical dose30 single240-control failure retained; it is not a new-dose120 result. Host transfer remains UNKNOWN.'])


def render(r):
    lines=['# B1 dose120 seed886102: fixed0–3000 prefix comparison','',
        '| Step | Historical dose30 | Historical dose120 | New dose30 | New dose120 | New dose120 minus30 | New dose120 relative difference |',
        '|---:|---:|---:|---:|---:|---:|---:|']
    for row in r['rows']:
        values=['MISSING' if row[k] is None else f'{row[k]:.9f}' for k in ('seed886101_dose30','seed886101_dose120','seed886102_dose30','seed886102_dose120','new_seed_dose120_minus_dose30')]
        lines.append('| '+str(row['step'])+' | '+' | '.join(values)+f" | {row['new_seed_dose120_relative_difference']:+.2%} |")
    lines += ['', f"Dose120 has lower observed loss at {r['dose120_lower_point_count']}/3 fixed post-initial points. Consistency across all1000/2000/3000 points: {r['dose120_lower_all_three_points']}. Initialization is retained separately, not counted as an improvement. Dose120 decreases {r['dose120_relative_reduction']:.2%} from its own initialization to3000. All points are preserved; no minimum-loss checkpoint is selected.", '',
        '| Step | Dose120 new seed minus historical seed | Historical dose120 minus dose30 |','|---:|---:|---:|']
    for row in r['rows']:
        a=row['same_dose120_new_minus_old'];b=row['historical_dose120_minus_dose30']
        lines.append(f"| {row['step']} | {'MISSING' if a is None else format(a,'+.9f')} | {'MISSING' if b is None else format(b,'+.9f')} |")
    lines += ['', f"Historical seed886101 dose120 is lower at only {r['historical_dose120_lower_point_count']}/3 points: it is higher than historical dose30 at2000 and3000. Thus the new seed's consistent early dose advantage does not reproduce as a universal cross-seed ordering. In the new seed the relative advantage narrows14.02%→13.22%→8.98%, rather than steadily widening.", '',
        'The same-seed dose contrast holds nominal optimizer seed, recipe, fixed update count and monitoring set constant. It changes trajectory count, trajectory content/coverage and effective exposure per trajectory together, so it cannot isolate the causal effect of data quantity. The historical curves are a second realized seed, with runtime/provider and continuous-versus-segmented execution differences; they do not identify a pure seed effect. Three repeated checkpoints are not three independent trials, and no per-episode uncertainty or significance test is supported.', '',
        'The observed fixed-point pattern is sufficient to update the early monitoring description, but not to select a dose, revise a threshold or stop/extend the registered schedule. Preserve final10000 selection and complete the existing paired dose/seed matrix. Registered native paired evaluation is still required to decide whether fitting differences transfer to behavior. No new budget or experimental launch follows from this report.', '',
        'Metric denominator: nine historical monitoring episodes, four fixed anchors each,16-step chunks and four normalized action channels. Masked L1 divides by non-padding tokens times four channels. The36 anchors are not independent episodes. Monitoring remains historical-only/no-selection. New dose120 updates=3000; native episodes=0. Grasp, lift, placement, success, generalization and mechanism remain unestablished; historical dose30 seed886101240-control failure is preserved.', '',
        '| Unit | Dose | Update loop s | Worker s | Setup s |','|---:|---:|---:|---:|---:|']
    for unit in r['units']:
        t=unit['timing'];lines.append(f"| {unit['index']:03d} | {unit['unit']['model']['dose']} | {t['update_loop_s']:.3f} | {t['worker_s']:.3f} | {t['setup_s']:.3f} |")
    lines += ['', 'Update-loop time is nested in worker time; setup is not pure transfer. Host transfer remains UNKNOWN. No cross-provider speed comparison is made.', '',
        'Evidence: original committed controller/source/release/acceptance bindings were checked for units000–003 and011–014, and16 selected terminal/event tar members were freshly hashed against their manifests. Full archive/model byte verification is inherited from original acceptance, not repeated here. Historical dose120 uses the existing verified small report with its hash and matching original contract; no large state or cache is loaded. No small member was missing, so no extraction directory was needed.', '',
        'Reproduce: `python -B -m research.b1_remaining_kaggle_20261025.dose120_prefix3000_analysis`. Two in-memory computations must match. Only the new report pair is written; no model/provider/GPU/controller change. Root owns Git backup.']
    return '\n'.join(lines)+'\n'


if __name__=='__main__':
    result=compute();assert result==compute(),'Fixed evidence changed'
    OUT.with_suffix('.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    OUT.with_suffix('.md').write_text(render(result),encoding='utf-8')
    print(json.dumps(dict(rows=result['rows'],consistent=result['dose120_lower_all_three_points'],lower_points=result['dose120_lower_point_count'])))

