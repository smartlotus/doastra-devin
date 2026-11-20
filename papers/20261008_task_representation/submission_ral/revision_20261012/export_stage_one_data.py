"""Build stage-one review data only after all200 control outcomes pass audit."""
from pathlib import Path
import csv,hashlib,json,shutil,subprocess,sys,tempfile,zipfile
import numpy as np

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[3]
OUT=ROOT/'papers/20261013_stage_one_encoder_study'

def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def main():
    control=read(ROOT/'reports/paper_encoder_control_20261013/RAW_AUDIT.json')
    if control['status']!='PASS' or control['episodes']!=200:raise ValueError('complete audited encoder control required')
    original=read(HERE/'EVIDENCE_AUDIT.json');sampler=read(HERE/'SAMPLER_PUBLICATION.json');robot=read(HERE/'ROBOT_PRIOR_AUDIT.json')
    if original['status']!='PASS' or robot['status']!='PASS':raise ValueError('original/supplement audits required')
    OUT.mkdir(exist_ok=True);out=OUT/'review_data';out.mkdir(exist_ok=True)
    with (HERE/'review_data/outcomes.csv').open(newline='',encoding='utf-8') as f:rows=list(csv.DictReader(f))
    for r in control['outcomes']:rows.append({k:r[k] for k in ('model','reset_seed','success','steps')})
    if len(rows)!=1300:raise ValueError('stage-one denominator')
    with (out/'outcomes.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=('model','reset_seed','success','steps'));w.writeheader();w.writerows(rows)
    shutil.copy2(HERE/'review_data/cost_samples.json',out/'cost_samples.json')
    shutil.copy2(HERE/'reproduce_stage_one_statistics.py',out/'reproduce_statistics.py')
    # Preserve the separate recovery evidence used by the paper, without
    # presenting later exploratory critics as a contribution of this study.
    for name in ('development_local_pilot.json','development_factor_pilot.json','reproduce_development.py',
                 'development_fresh.json','reproduce_fresh.py','development_shared_cut.json',
                 'development_shared_cut_traces.npz','reproduce_shared_cut.py'):
        shutil.copy2(HERE/'review_data'/name,out/name)
    export_correction_predictions(out)
    for script in ('statistics','development','fresh','shared_cut'):
        subprocess.run([sys.executable,'-B',f'reproduce_{script}.py'],cwd=out,check=True,capture_output=True)
    for script in ('development','fresh','shared_cut'):
        if read(out/f'reproduced_{script}.json')!=read(HERE/'review_data'/f'reproduced_{script}.json'):
            raise ValueError('unchanged separate study differs:'+script)
    reproduced=read(out/'reproduced_statistics.json')
    for name,s in control['summary'].items():
        require_equal(reproduced['summary'][name]['wilson_95'],s['wilson_95'],name+' Wilson')
        if reproduced['summary'][name]['successes']!=s['successes']:raise ValueError('control count')
    for seed,v in control['trained_minus_untrained'].items():
        got=reproduced['contrasts'][f'fte_{seed}_minus_untrained_{seed}']
        for key in ('difference_pp','wins','losses','mcnemar_p','paired_bootstrap_95_pp'):require_equal(got[key],v[key],key)
        require_equal(got['holm_p'],v['holm_two_encoder_control_p'],'encoder Holm')
    if reproduced['encoder_control_reading']!=control['reading']:raise ValueError('encoder reading differs')
    for name,prior in read(HERE/'review_data/reproduced_statistics.json')['summary'].items():
        got=reproduced['summary'][name]
        if got['successes']!=prior['successes'] or got['n']!=prior['n']:raise ValueError('original counts differ')
        require_equal(got['wilson_95'],prior['wilson95'],'original Wilson')
    previous=read(HERE/'review_data/reproduced_statistics.json')
    for name,prior in previous['contrasts'].items():
        got=reproduced['contrasts'][name]
        for old,new in (('difference_pp','difference_pp'),('wins','wins'),('losses','losses'),('exact_mcnemar_p','mcnemar_p'),('pointwise_paired_bootstrap_95_pp','paired_bootstrap_95_pp')):require_equal(got[new],prior[old],name+' '+new)
        if 'holm_p' in prior:require_equal(got['holm_p'],prior['holm_p'],name+' Holm')
    for name,prior in previous['costs'].items():
        for key in ('p50_ms','p95_ms','parameters'):require_equal(reproduced['costs'][name][key],prior[key],name+' '+key)
    correction=read(HERE/'CORRECTION_AUDIT.json')
    for arm,mae in reproduced['correction_mae_mm'].items():
        prior=correction['arms'][arm]['cpu_recomputed_mae_mm']
        if abs(mae-prior)>0.0001 or f'{mae:.4f}'!=f'{prior:.4f}':raise ValueError('published correction MAE differs')
    (out/'README.md').write_text('''# Anonymous stage-one numerical data

Run `python reproduce_statistics.py` with Python and NumPy. It reproduces1300 outcomes/13 policy instances sharing100 physical reset identifiers,15 paired contrasts, four separate Holm families,11 measured timing records and the supplied52-label correction-fit arithmetic. Untrained controls were not timed; no latency is imputed. Intervals are pointwise and conditional on fixed endpoints. The added200 outcomes reuse the inspected P1 pool and one fixed untrained encoder realization; they are not independent confirmation or a random-encoder population sample.

Run reproduce_development.py, reproduce_fresh.py and reproduce_shared_cut.py for separate36 known-state continuations,120 prospective method outcomes and three common-state branches. Do not combine their denominators with the main1300. This archive contains numerical evidence and supplied predictions/physical arrays; it does not rerun neural training, all serving images or the simulator. Proposed correction labels are not teacher-executed recovery demonstrations. Inherited teacher data/cost and author factual declarations are not reconstructed. No credentials, model weights, private repository link or local username is included.
''',encoding='utf-8')
    manifest={p.name:sha(p) for p in out.iterdir() if p.is_file() and p.name!='MANIFEST.json'}
    (out/'MANIFEST.json').write_text(json.dumps({'files':manifest,'models':13,'outcomes':1300,'contrasts':15,'cost_records':11},indent=2)+'\n',encoding='utf-8')
    archive=OUT/'anonymous_review_data.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        for p in sorted(out.iterdir()):
            if p.is_file():z.write(p,'review_data/'+p.name)
    # Run actual archived scripts after removing all cached numerical outputs.
    with tempfile.TemporaryDirectory(prefix='stage_one_review_',dir=OUT) as tmp:
        with zipfile.ZipFile(archive) as z:
            for name in z.namelist():
                p=Path(name)
                if len(p.parts)!=2 or p.parts[0]!='review_data':raise ValueError('archive path')
                raw=z.read(name)
                if any(s in raw.lower() for s in (b'28389',b'smartlotus',b'c:\\users',b'github.com/smartlotus')):raise ValueError('anonymous identity leakage')
                if p.name.startswith('reproduced_'):continue
                Path(tmp,p.name).write_bytes(raw)
        for name in ('statistics','development','fresh','shared_cut'):
            subprocess.run([sys.executable,'-B',f'reproduce_{name}.py'],cwd=tmp,check=True,capture_output=True)
            if read(Path(tmp)/f'reproduced_{name}.json')!=read(out/f'reproduced_{name}.json'):raise ValueError('archived recalculation:'+name)
    receipt={'status':'PASS','outcomes':1300,'models':13,'contrasts':15,'cost_records':11,
        'all_four_archived_scripts_executed_without_cached_outputs':True,'source_control_audit_sha256':sha(ROOT/'reports/paper_encoder_control_20261013/RAW_AUDIT.json'),
        'original_review_package_audit_sha256':sha(HERE/'REVIEW_PACKAGE_AUDIT.json'),
        'archive_sha256':sha(archive),'correction_prediction_scope':'saved CPU predictions,not a model/training rerun',
        'scope':'numerical reproduction and source-audit agreement;not independent scientific replication or journal acceptance'}
    (OUT/'REVIEW_PACKAGE_AUDIT.json').write_text(json.dumps(receipt,indent=2)+'\n',encoding='utf-8')
    print('Stage-one numerical package PASS:1300 outcomes,15 contrasts,11 actual timings;four archived scripts executed.')

def require_equal(a,b,label):
    if not np.allclose(a,b,rtol=0,atol=1e-12):raise ValueError(label)

def export_correction_predictions(out):
    # Reuse the previously executed helper's saved arrays. Do not repeat model
    # inference on CPU or contend with the active GPU experiment.
    run=ROOT/'runs/fte_correction_20261008';cfg=read(run/'CORRECTION_CONFIG.json')
    evidence=read(HERE/'CORRECTION_AUDIT.json')
    helper=read(ROOT/'reports/paper_encoder_control_20261013/PACKAGE_HELPER_CHECK.json')
    source=ROOT/'.runtime/stage_one_correction_export_check/correction_predictions.npz'
    if helper['status']!='PASS_EXISTING_EVIDENCE_HELPERS':raise ValueError('saved helper evidence required')
    for file in (run/'CORRECTION_FEATURES.npz',run/'CORRECTION_CONFIG.json',Path(cfg['bridge_run'])/'ACTION_STATS.json'):
        if sha(file)!=evidence['sources_sha256'][file.relative_to(ROOT).as_posix()]:raise ValueError('correction source input differs')
    with np.load(run/'CORRECTION_FEATURES.npz',allow_pickle=False) as original, np.load(source,allow_pickle=False) as saved:
        if set(saved.files)!=set(cfg['arms'])|{'labels'} or not np.array_equal(saved['labels'],original['labels']):raise ValueError('saved correction label identity')
        for arm in cfg['arms']:
            pointer=read(run/arm/'HEAD_POINTER.json')
            if sha(pointer['checkpoint'])!=pointer['sha256'] or pointer['sha256']!=evidence['arms'][arm]['endpoint_sha256']:raise ValueError('correction endpoint differs')
            if saved[arm].shape!=(52,6,2) or not np.isfinite(saved[arm]).all():raise ValueError('saved correction predictions')
            mae=float(np.abs(saved[arm].astype(np.float64)-saved['labels'].astype(np.float64)).mean()*1000)
            require_equal(mae,helper['correction_mae_mm'][arm],'previously executed helper MAE')
    shutil.copy2(source,out/'correction_predictions.npz')
    (out/'correction_prediction_provenance.json').write_text(json.dumps({
        'predictions_sha256':sha(source),'original_model_audit_sha256':sha(HERE/'CORRECTION_AUDIT.json'),
        'helper_evidence_sha256':sha(ROOT/'reports/paper_encoder_control_20261013/PACKAGE_HELPER_CHECK.json'),
        'scope':'Previously saved CPU predictions reused; no new neural inference. Labels, endpoint identities and all prior helper MAEs checked.'},indent=2)+'\n',encoding='utf-8')


if __name__=='__main__':main()
