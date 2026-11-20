"""Read fixed accepted dose120 step0/1000 and matched early monitor comparators."""
import hashlib
import json
import tarfile
from pathlib import Path
from research.b1_remaining_kaggle_20261025.archive_retention import binding, digest

ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/'.runtime/b1_remaining_kaggle_20261025/formal_batch001'
OUT=ROOT/'reports/b1_remaining_kaggle_20261025/DOSE120_PREFIX1000_ANALYSIS_001'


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
    for index in (0,1,11,12):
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
        spec=terminal['unit'];expected_dose=30 if index<2 else 120
        assert spec['model']==dict(id=f'dose{expected_dose}_seed886102',dose=expected_dose,seed=886102)
        assert spec['end_step']==(0 if index in (0,11) else 1000)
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
    for history in curves.values():assert [v['step'] for v in history]==[0,1000]
    old120=historical.get('historical_dose120',{}).get('validation_history',[])
    old120={r['step']:r['l1'] for r in old120}
    old30={r['step']:r['l1'] for r in old30['historical_validation_history']}
    rows=[]
    for i,step in enumerate((0,1000)):
        new30=curves[30][i]['l1'];new120=curves[120][i]['l1']
        rows.append(dict(step=step,seed886101_dose30=old30[step],seed886101_dose120=old120.get(step),
            seed886102_dose30=new30,seed886102_dose120=new120,
            new_seed_dose120_minus_dose30=new120-new30,
            same_dose120_new_minus_old=None if step not in old120 else new120-old120[step]))
    return dict(status='FIXED_ACCEPTED_DOSE120_PREFIX1000_MONITOR_ANALYSIS',rows=rows,units=units,
        source_sha256=sources,new_dose120_updates=1000,new_native_episodes=0,
        dose120_relative_reduction=1-rows[1]['seed886102_dose120']/rows[0]['seed886102_dose120'],
        new_seed_step1000_dose120_relative_difference=rows[1]['seed886102_dose120']/rows[1]['seed886102_dose30']-1,
        historical_tier='Existing verified historical small reports; no fresh checkpoint/provider verification',
        metric=dict(training_doses=[30,120],monitoring_episodes=len(contract['data']['validation_ids']),
            anchors_per_episode=4,chunk_steps=16,channels=4,denominator='non-padding tokens times four normalized action channels',
            role=contract['validation_source_and_role'],recipe=contract['recipe']),
        verification='Eight selected small tar members freshly hashed; original committed source/release/acceptance identity validated without state loads or large archive rehash.',
        limitations=['Two early points per new-dose curve, one new optimizer seed; no independent confirmation or per-episode uncertainty.',
            'Same-seed dose comparison holds nominal seed/recipe/monitor fixed, but changes data composition and effective exposure per trajectory; no pure cardinality causal claim.',
            'Historical seed comparison additionally changes runtime/provider/continuous-versus-segmented execution; seed variance is not identified.',
            'No new closed-loop behavior, no checkpoint selection, no altered final10000 schedule or extra budget.',
            'Historical dose30 single240-control failure retained; it is not a new-dose120 result. Host transfer remains UNKNOWN.'])


def render(r):
    rows=r['rows'];end=rows[1]
    relation='lower' if end['new_seed_dose120_minus_dose30']<0 else 'higher' if end['new_seed_dose120_minus_dose30']>0 else 'equal'
    lines=['# B1 dose120 seed886102: accepted0–1000 monitor analysis','',
        '| Step | Old seed886101 dose30 | Old seed886101 dose120 | New seed886102 dose30 | New seed886102 dose120 |','|---:|---:|---:|---:|---:|']
    for row in rows:
        values=['MISSING' if row[k] is None else f'{row[k]:.9f}' for k in ('seed886101_dose30','seed886101_dose120','seed886102_dose30','seed886102_dose120')]
        lines.append('| '+str(row['step'])+' | '+' | '.join(values)+' |')
    lines += ['',f"The accepted dose120 prefix falls {r['dose120_relative_reduction']:.2%} from its own initialization. At1000 updates its loss is {relation} than dose30 under the same nominal seed: difference {end['new_seed_dose120_minus_dose30']:+.9f}, relative difference {r['new_seed_step1000_dose120_relative_difference']:+.2%}. The same-dose historical seed difference is {end['same_dose120_new_minus_old'] if end['same_dose120_new_minus_old'] is not None else 'MISSING'}. These comparisons preserve both fixed points and do not choose a best checkpoint.",'',
        'The historical dose120 values exist in the previously verified small prefix report; this analysis binds that report hash and original contract hash without reloading historical state. Original new-unit source/release/controller acceptance is revalidated. Eight small raw tar members pass fresh SHA checks; model tensors and evicted caches are never loaded.','',
        'Interpretation: the same-seed contrast is an early, matched-recipe dose signal, not an isolated data-count effect. The120-trajectory set changes content/coverage and effective exposure per trajectory at fixed updates. Only one new seed and two early observations are available. Cross-seed historical comparisons also mix provider/runtime and continuous versus segmented execution. Do not infer seed causality, significance, eventual ranking or superiority from these values.','',
        f"Metric: {r['metric']['monitoring_episodes']} historical monitoring episodes, four fixed anchors each,16-step chunks and four normalized action channels; divide masked absolute error by non-padding tokens times four channels. The36 anchors are not36 independent episodes. Monitoring remains HISTORICAL_MONITOR_ONLY_NO_SELECTION.",'',
        '| Unit | Dose | Update loop s | Worker s | Setup s |','|---:|---:|---:|---:|---:|']
    for u in r['units']:
        t=u['timing'];lines.append(f"| {u['index']:03d} | {u['unit']['model']['dose']} | {t['update_loop_s']:.3f} | {t['worker_s']:.3f} | {t['setup_s']:.3f} |")
    lines += ['', 'Update loop is nested inside worker time. Setup includes environment preparation; neither setup nor these timers measure host transfer, which remains UNKNOWN. No cross-provider speedup is claimed.','',
        'New dose120 optimizer updates=1000; new native episodes=0. No student grasp/lift/placement or task success has been measured. Preserve the old dose30 seed886101 failed240-control episode as historical evidence, not as a dose120 outcome. Continue only the original frozen schedule and fixed10000 endpoints; later registered paired dose/seed and native evidence remains necessary.','',
        'Reproduce: `python -B -m research.b1_remaining_kaggle_20261025.dose120_prefix_analysis`. Two independent in-memory computations must match. Only this new report pair is written; no cloud/model/large-cache access or controller modification. Root owns Git backup.']
    return '\n'.join(lines)+'\n'


if __name__=='__main__':
    result=compute();assert result==compute(),'Fixed evidence changed'
    OUT.with_suffix('.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    OUT.with_suffix('.md').write_text(render(result),encoding='utf-8')
    print(json.dumps({k:result[k] for k in ('rows','dose120_relative_reduction','new_seed_step1000_dose120_relative_difference')}))
