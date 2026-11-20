"""Synthetic 129-row packet exercises the real reader; never real source admission."""
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time
import numpy as np
import bundle
import fresh

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
SNAPSHOT=ROOT/'reports/branch1_round2_colab_20261021/source_snapshot'


def fixture(root):
    adapter,atomic,digest=fresh.training_modules(SNAPSHOT)
    common=root/'fixture_arrays';common.mkdir()
    arrays={'observation.state':np.zeros((2,6)), 'action':np.zeros((1,4)),
        'observation.images.cam_top':np.zeros((2,128,128,3),np.uint8),
        'observation.images.cam_side':np.zeros((2,128,128,3),np.uint8)}
    for key,value in arrays.items():np.save(common/(key+'.npy'),value,allow_pickle=False)
    rows=[];units=[];(root/'provenance').mkdir()
    for index in range(129):
        seed=944000+index if index<120 else 880000+index
        eid='fixture_'+str(seed);identity='FIXTURE_ONLY_NOT_REAL_SCIENTIFIC_SOURCE'
        manifest=dict(identity_hash=identity,fixture_only=True)
        manifest_path=root/'fixture_manifest.json'
        if not manifest_path.exists():atomic(manifest_path,manifest)
        mh=fresh.sha(manifest_path)
        target=root/'provenance'/('manifest_'+mh+'.json')
        if not target.exists():target.write_bytes(manifest_path.read_bytes())
        raw_sha=hashlib.sha256(('FIXTURE_NOT_RAW_'+str(seed)).encode()).hexdigest()
        receipt=dict(identity=identity,seed=seed,steps=1,trace_sha256=raw_sha,success=True,error=None,fixture_only=True)
        receipt_path=root/'provenance'/('episode_'+eid+'.json');atomic(receipt_path,receipt)
        row=dict(id=eid,group='fixture_group_'+str(seed),seed=seed,frames=1,
            partition='train' if index<120 else 'validation',status='COLLECTED',
            initial_goal=[.2,.1,.01],source_manifest_sha256=mh,trace_sha256=raw_sha,files={})
        for key in arrays:
            relative='episodes/'+eid+'/'+key+'.npy';p=root/relative;p.parent.mkdir(parents=True,exist_ok=True)
            os.link(common/(key+'.npy'),p);row['files'][key]=dict(path=relative,sha256=fresh.sha(p))
        rows.append(row);units.append(dict(id=eid,episode_receipt_sha256=fresh.sha(receipt_path),
            cached_features=row['files'],raw_trace_sha256=raw_sha,fixture_only=True))
    # Remove fixture generation scratch; only actual packet members remain.
    for path in common.iterdir():path.unlink()
    common.rmdir();manifest_path.unlink()
    parent=dict(fixture_only=True,note='Synthetic reader integration; no real expert roots')
    atomic(root/'ORIGINAL_DATASET_RECEIPT.json',parent)
    base=[r['id'] for r in rows[:30]]
    stats={key:dict(mean=[0]*width,std=[.001]*width) for key,width in [('observation.state',6),('action',4)]}
    experiment=dict(campaign_id='fixture_not_training',doses=[30,120],seeds=[886101,886102,886103],
        model_order=[dict(id=f'dose{dose}_seed{seed}',dose=dose,seed=seed) for seed in (886101,886102,886103) for dose in (30,120)],
        development_roots=list(range(941000,941020)),confirmation_roots=list(range(942000,942040)))
    m=dict(schema=adapter.SCHEMA,line_id='branch1_cubeplace',source='simulation_expert',
        source_profile='FRESH_SAME_CLOUD120_MAX133',fixture_only=True,
        parent_bundle_sha256=fresh.sha(root/'ORIGINAL_DATASET_RECEIPT.json'),
        task_contract=dict(spec=dict(task='cube_place',image_size=128,max_delta=.008,control_hz=10,place_tolerance=.018)),
        recipe=adapter.RECIPE,episodes=rows,stats=stats,experiment=experiment,
        data=dict(base30_ids=base,fit_ids=base,expanded_ids=[r['id'] for r in rows[:120]],pending=[],
            validation_ids=[r['id'] for r in rows[120:]],reserved_test_metadata=[],stats_sha256=digest(stats)))
    m['contract_id']=adapter.contract_hash(m);atomic(root/'cubeplace_contract.json',m)
    atomic(root/'SOURCE_ADMISSION.json',dict(units=units,fixture_only=True))
    atomic(root/'ADMISSION.json',dict(status='PASS_FRESH120_SOURCE_AND_PORTABLE_VIEW_NOT_GPU_QUALIFIED',train=120,fixture_only=True))
    runtime=root.parent/'fixture_runtime.json';atomic(runtime,{'fixture_not_runtime':True})
    plan=root.parent/'fixture_plan.json'
    atomic(plan,dict(status='FROZEN_FRESH120_BUNDLE',fixture_only=True,
        dataset_contract_sha256=fresh.sha(root/'cubeplace_contract.json'),runtime_implementation_sha256=fresh.sha(runtime),
        training_source_sha256={p.relative_to(SNAPSHOT).as_posix():fresh.sha(p)
            for package in ('cubeplace_unit','portable_unit') for p in sorted((SNAPSHOT/package).glob('*.py'))},
        experiment=experiment,max_packet_bytes=64*1024**2,qualification_run_name='FIXTURE_NOT_QUALIFICATION'))
    return runtime,plan


def main():
    started=time.monotonic()
    with tempfile.TemporaryDirectory(dir=HERE,prefix='reader_fixture_') as tmp:
        parent=Path(tmp);root=parent/'packet';root.mkdir()
        runtime,plan=fixture(root)
        try:bundle.finish(root,SNAPSHOT,runtime,plan,parent/'forbidden.tar.gz')
        except ValueError as error:assert 'Synthetic fixture' in str(error)
        else:raise AssertionError('Fixture promoted to scientific packet')
        result=bundle.finish(root,SNAPSHOT,runtime,plan,parent/'fixture.tar.gz',allow_fixture=True)
        assert result['actual_reader']['status']=='PASS_ACTUAL_FIXED_WORKER_INPUT_READER'
        assert fresh.read(root/'manifest.json')['status']=='FIXTURE_ONLY_NOT_LAUNCHABLE'
        assert fresh.read(root/'manifest.json')['budget']['max_cu'] is None
        # Mutation must be rejected by the real reader, before model construction.
        receipt=next((root/'provenance').glob('episode_*.json'))
        value=fresh.read(receipt);value['seed']+=1;receipt.write_text(json.dumps(value))
        import subprocess,sys
        code='import sys;from pathlib import Path;root=Path(sys.argv[1]);sys.path.insert(0,str(root));from cubeplace_unit.worker import load_inputs;load_inputs(root,formal=True)'
        corrupt=subprocess.run([sys.executable,'-I','-B','-c',code,str(root)],capture_output=True,text=True,timeout=60)
        assert corrupt.returncode!=0 and 'Missing or changed asset' in corrupt.stderr
        proof=dict(status='PASS_SYNTHETIC_FULL_PACKET_ACTUAL_WORKER_READER',
            actual_reader=result['actual_reader'],synthetic_rows=129,legal_train_fixture_rows=120,
            synthetic_validation_rows=9,feature_files=516,corruption_rejected_before_model=True,
            production_fixture_promotion_refused=True,
            temporary_fixture_deleted=True,actual_expert_data_exported=0,training_updates=0,
            VM_allocations=0,native_calls=0,budget_frozen=False,elapsed_seconds=time.monotonic()-started)
    fresh.save(HERE/'BUNDLE_READER_FIXTURE_VERIFICATION.json',proof)
    print(json.dumps(proof))


if __name__=='__main__':main()
