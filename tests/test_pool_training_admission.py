"""Synthetic evidence boundaries only; no GPU, simulation or real data admission."""
from pathlib import Path
from collections import Counter
import hashlib
import json
import tempfile
import unittest

from scripts.colab_cli_20261020.pool_training_admission import (
    SUCCESS, canonical_digest, validate_metadata, verify_files,
)
from research.pusht_pool_a160_20261021_v1.common import selection


def fixture(old_durable='unused_fixture_only'):
    rows, audits = [], {}
    statuses = dict(QUALIFIED='QUALIFIED_RAW_ADMISSION_PASS',
        LABEL_FAIL='LABEL_FAIL_RAW_OUTCOME_CONFIRMED_NOT_TRAINABLE',
        RESOURCE_CENSORED='RESOURCE_CENSORED_PREFIX_AUDITED_NOT_TRAINABLE')
    remaining = 0
    for i in range(160):
        condition = 'home' if i % 2 == 0 else 'target_x_p030'
        if i < 112:
            qualified = (i % 2 == 0 and i <= 102) or (i % 2 == 1 and i <= 93)
            if qualified:
                status = 'QUALIFIED'
            else:
                status = 'LABEL_FAIL' if remaining < 8 else 'RESOURCE_CENSORED'
                remaining += 1
        else:
            status = 'UNKNOWN' if i == 112 else ('NOT_RUN' if i < 128 else 'QUALIFIED')
        root = 2036103000+i if i < 128 else 2036104000+i-128
        row = dict(root=root, ordinal=i, condition=condition, key=str(root)+'|'+condition,
            delta=[0.,0.] if condition == 'home' else [.03,0.], status=status,
            source_contract='a'*64 if i < 128 else 'new',
            stratum='historical' if i < 128 else 'prospective', initial_fingerprint=str(root),
            label_qualified=status == 'QUALIFIED')
        rows.append(row)
        if status in statuses:
            audits[str(root)] = dict(root=root, source_contract=row['source_contract'],
                original_status=status, status=statuses[status], label_qualified=status == 'QUALIFIED',
                raw_hashes_verified=True, native_fields=22, initial_fingerprint=str(root))
    keys = ('root','ordinal','condition','delta','key')
    c = dict(parent_contract_id='a'*64, historical_units=[{k:r[k] for k in keys} for r in rows[:128]],
        collection_units=[{k:r[k] for k in keys} for r in rows[128:]], holdout_roots=list(range(9000,9048)),
        max_export_array_bytes=32*1024**3, old_durable=old_durable,
        source_sha256={'research/pusht_pool_a160_20261021_v1/admission_audit.py':'b'*64},
        compatibility={'fixture_sha256':'c'*64})
    c['contract_id'] = canonical_digest(c)
    for r in rows[128:]: r['source_contract'] = c['contract_id']
    for r in rows[128:]: audits[str(r['root'])]['source_contract'] = c['contract_id']
    chosen = selection(rows,audits,c)
    by_root = {r['root']:r for r in rows}
    episodes = [dict(id=str(root),root=root,source='simulation_expert',
        source_contract=by_root[root]['source_contract'],pool_contract=c['contract_id'],
        stratum=by_root[root]['stratum'],condition=by_root[root]['condition'],
        initial_fingerprint=str(root),label_qualified=True,split='train',steps=1)
        for root in chosen['large_roots']]
    reconciliation = dict(contract_id=c['parent_contract_id'], units=[dict(
        root=r['root'], producer_status=r['status'], disposition=(
            'COMMITTED_RAW_NOT_INDEPENDENTLY_AUDITED' if r['ordinal'] < 112 else
            'OPENED_WITHOUT_DURABLE_COMMIT' if r['ordinal'] == 112 else 'NO_DURABLE_OPEN_OR_COMMIT'))
        for r in rows[:128]])
    old_audits = {k:v for k,v in audits.items() if int(k) < 2036104000}
    old = dict(status='PASS_ALL112_COMMITTED_RAW_AUDITS',source_contract=c['parent_contract_id'],
        raw_committed=112,registered=128,audits=old_audits)
    compat = dict(status='PASS_SAVED_STATE_RENDER_COMPATIBILITY_NO_PHYSICS',physics_steps=0,resets=0,
        formal_updates=0,native_calls=dict(model_constructors=1,data_constructors=2,
            renderer_constructors=1,renders=6,engineering_restores=3,forward_calls=3),
        measured_public_api_calls=dict(mj_setState=3,mj_forward=3,mj_step=0,mj_step1=0,mj_step2=0,
            mj_resetData=0,mj_resetDataKeyframe=0),comparisons=[dict(frame=i,
            numeric={'state':{'passed':True}},cameras={cam:dict(equal=True,differing_values=0,
            actual_sha256='d'*64,expected_sha256='d'*64) for cam in ('cam_top','cam_side')})
            for i in (0,1,49)])
    result = dict(status=SUCCESS,error=None,contract_id=c['contract_id'],registered=160,
        formal_updates=0,units=rows,outcomes=dict(Counter(r['status'] for r in rows)),
        audited_count=len(audits),completed_wall=2.)
    owner = dict(pid=99,contract_id=c['contract_id'],started_wall=1.)
    exited = dict(pid=99,contract_id=c['contract_id'],status=SUCCESS,exited_wall=3.)
    quality = dict(contract_id=c['contract_id'],status='SEALED_WITH_MISSING',registered=160,
        outcomes=result['outcomes'],selected=96,base=24,formal_updates=0,
        retrospective_stratum_disclosed=True,source_contracts=sorted({e['source_contract'] for e in episodes}))
    return dict(c=c,result=result,owner=owner,exit_receipt=exited,reconciliation=reconciliation,
        old_admission=old,compatibility=compat,audits=audits,selected=chosen,quality=quality,
        episodes=episodes,fit_roots=chosen['small_roots'])


class AdmissionTests(unittest.TestCase):
    def test_real_array_reader_checks_hashes_and_recomputes_unpadded_stats(self):
        import numpy as np
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder); durable=root/'pool'; dataset=durable/'dataset'; old=root/'old'
            f=fixture(str(old)); assets=[]; qparts=[]; aparts=[]
            def save(path,value):
                path.parent.mkdir(parents=True,exist_ok=True)
                path.write_text(json.dumps(value)+'\n')
            def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()
            def asset(path):
                assets.append(dict(relative_path=path.relative_to(dataset).as_posix(),
                    size_bytes=path.stat().st_size,sha256=sha(path)))
            for name,key in [('RESULT','result'),('OWNER','owner'),('OWNER_EXIT','exit_receipt'),
                             ('OLD_RAW_ADMISSION','old_admission'),('SOURCE_COMPATIBILITY','compatibility')]:
                save(durable/(name+'.json'),f[key])
            save(durable/'SOURCE_COMPATIBILITY.COMMITTED.json',dict(
                sha256=sha(durable/'SOURCE_COMPATIBILITY.json'),fixture_sha256='c'*64))
            raw_hashes={}
            for row in f['result']['units']:
                key=str(row['root'])
                if key not in f['audits']: continue
                audit=durable/'audits'/(key+'.json'); save(audit,f['audits'][key])
                raw_hashes[key]=hashlib.sha256(key.encode()).hexdigest()
                save(audit.with_suffix('.COMMITTED.json'),dict(sha256=sha(audit),
                    archive_sha256=raw_hashes[key],auditor_sha256='b'*64))
                original=dict(row); original.pop('stratum')
                save((old if row['stratum']=='historical' else durable)/(f'root_{key}.COMMITTED.json'),
                    dict(row=original,sha256=raw_hashes[key]))
            for i,e in enumerate(f['episodes']):
                dest=dataset/'episodes'/e['id'];dest.mkdir(parents=True)
                q=np.stack([np.arange(5,dtype=np.float32)+i,np.arange(5,dtype=np.float32)+10000+i])
                a=np.array([[i/100,i/200]],dtype=np.float32)
                values=dict(cam_top=np.zeros((2,224,224,3),np.uint8),
                    cam_side=np.zeros((2,224,224,3),np.uint8),joint_state=q,action_xy=a,
                    time=np.array([0.,.1]))
                for key,value in values.items():
                    path=dest/(key+'.npy');np.save(path,value,allow_pickle=False);asset(path)
                e['arrays']={k:(dest/(k+'.npy')).relative_to(dataset).as_posix()
                    for k in ('cam_top','cam_side','joint_state','action_xy')}
                e['timestamps']=(dest/'time.npy').relative_to(dataset).as_posix()
                source=dest/'SOURCE_RECEIPT.json'
                save(source,dict(row=next(r for r in f['result']['units'] if r['root']==e['root']),
                    raw_audit=f['audits'][e['id']],original_archive={'sha256':raw_hashes[e['id']]},
                    pool_contract=f['c']['contract_id']));asset(source)
                if e['root'] in f['fit_roots']: qparts.append(q[:-1].astype(np.float64));aparts.append(a.astype(np.float64))
            stats={}
            for key,parts in [('state',qparts),('action',aparts)]:
                v=np.concatenate(parts);stats[key]=dict(count=len(v),mean=v.mean(0).tolist(),
                    std=np.maximum(v.std(0),1e-6).tolist())
            stats['images']=dict(mean=[.485,.456,.406],std=[.229,.224,.225])
            for name,value in [('EPISODES',f['episodes']),('ATTEMPT_MANIFEST',dict(registered=160,units=f['result']['units'])),
                               ('SELECTION_24_96',f['selected']),('BASE24_STATS',dict(fit_roots=f['fit_roots'],stats=stats)),
                               ('DATA_QUALITY_REPORT',f['quality'])]:
                path=dataset/(name+'.json');save(path,value);asset(path)
            manifest=dict(contract_id=f['c']['contract_id'],status='DATA_ADMITTED_CONDITIONAL',
                historical_outcomes_known_before_amendment=True,assets=assets)
            save(dataset/'DATASET_DIGEST.json',manifest)
            contract=root/'contract.json';save(contract,f['c'])
            reconciliation=root/'reconciliation.json';save(reconciliation,f['reconciliation'])
            verdict=verify_files(durable,contract,reconciliation,30)
            self.assertEqual(verdict['status'],'POOL_ARRAYS_AND_STATS_VERIFIED_NOT_GPU_QUALIFIED')
            # Hashes alone are insufficient: self-consistent changed stats must fail semantic checks.
            stats['state']['count']+=1
            path=dataset/'BASE24_STATS.json';save(path,dict(fit_roots=f['fit_roots'],stats=stats))
            item=next(a for a in assets if a['relative_path']=='BASE24_STATS.json')
            item.update(size_bytes=path.stat().st_size,sha256=sha(path));save(dataset/'DATASET_DIGEST.json',manifest)
            with self.assertRaisesRegex(ValueError,'unpadded'): verify_files(durable,contract,reconciliation,30)
            # No capsule, raw archive, model or real collector was involved in this synthetic fixture.

    def test_complete_metadata_preserves_two_sources_and_old_unknown(self):
        f=fixture(); verdict=validate_metadata(**f)
        self.assertEqual(len(verdict['source_contracts']),2)
        self.assertEqual(f['result']['units'][112]['status'],'UNKNOWN')
        self.assertEqual(verdict['formal_updates'],0)

    def test_running_wrong_owner_missing_negative_or_new_notrun_rejected(self):
        for kind in ('running','owner','negative','new_notrun','contract','time'):
            with self.subTest(kind=kind):
                f=fixture()
                if kind=='running': f['result']['status']='RUNNING'
                if kind=='owner': f['exit_receipt']['pid']=100
                if kind=='negative': del f['audits'][next(k for k,v in f['audits'].items() if not v['label_qualified'])]
                if kind=='new_notrun': f['result']['units'][-1]['status']='NOT_RUN'
                if kind=='contract': f['c']['holdout_roots'][0]=123
                if kind=='time': f['result']['completed_wall']=float('nan')
                with self.assertRaises(ValueError): validate_metadata(**f)

    def test_compatibility_claim_without_exact_pixels_counts_or_numeric_rejected(self):
        for kind in ('missingframe','pixel','physics','numeric','fixture'):
            with self.subTest(kind=kind):
                f=fixture(); c=f['compatibility']
                if kind=='missingframe': c['comparisons'].pop()
                if kind=='pixel': c['comparisons'][0]['cameras']['cam_top']['differing_values']=1
                if kind=='physics': c['measured_public_api_calls']['mj_step']=1
                if kind=='numeric': c['comparisons'][0]['numeric']['state']['passed']=False
                if kind=='fixture': c['comparisons'][0]['frame']=2
                with self.assertRaises(ValueError): validate_metadata(**f)

    def test_source_relabelling_selection_and_stats_leakage_rejected(self):
        for kind in ('source','stratum','selection','stats','physical'):
            with self.subTest(kind=kind):
                f=fixture()
                if kind=='source': f['episodes'][-1]['source_contract']='a'*64
                if kind=='stratum': f['episodes'][-1]['stratum']='historical'
                if kind=='selection': f['selected']['large_roots']=list(reversed(f['selected']['large_roots']))
                if kind=='stats': f['fit_roots']=f['selected']['large_roots']
                if kind=='physical': f['episodes'][0]['initial_fingerprint']='different'
                with self.assertRaises(ValueError): validate_metadata(**f)

    def test_file_reader_refuses_missing_terminal_without_creating_anything(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder); c=root/'contract.json'
            c.write_text(json.dumps(fixture()['c']))
            before=list(root.iterdir())
            with self.assertRaises(FileNotFoundError): verify_files(root,c,root/'reconciliation.json',10)
            self.assertEqual(list(root.iterdir()),before)


if __name__=='__main__': unittest.main()
