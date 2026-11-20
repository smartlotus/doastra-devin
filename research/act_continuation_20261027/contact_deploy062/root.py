"""Single-save suffix060 deployment; reuses source052 with a hashed small overlay."""
import hashlib
import importlib.util
import json
from pathlib import Path
from research.act_continuation_20261027.contact_deploy055 import continuation

ROOT=continuation.prior.ROOT
BASE=ROOT/'.runtime/act_contact_control062'
REF='lotus30/act-contact-cpu062'
ACCESS='lotus30/act-contact-access062'
PLAN=ROOT/'reports/project_status_20261028/act_contact_suffix060/PLAN.json'
OVERLAY=[
 'research/act_continuation_20261027/contact_numeric059/equivalence.py',
 'research/act_continuation_20261027/contact_suffix060/replay.py',
 'research/act_continuation_20261027/contact_suffix060/launch.py',
 'research/act_continuation_20261027/contact_deploy062/entry.py',
 'reports/project_status_20261028/act_contact_suffix060/PLAN.json',
]

def payload():
    from research.act_continuation_20261027.contact_suffix060.replay import enforce_plan
    enforce_plan(json.loads(PLAN.read_bytes()))
    result={p:dict(text=(ROOT/p).read_bytes().decode('utf8'),sha256=hashlib.sha256((ROOT/p).read_bytes()).hexdigest()) for p in OVERLAY}
    if sum(len(v['text'].encode()) for v in result.values())>100000:raise ValueError('OVERLAY_CAP')
    return result

def notebook(binding,access):
    nb=continuation.make_notebook(binding,access)
    source=''.join(nb['cells'][0]['source'])
    marker="config=source/'DEPLOY_BINDING.json'"
    assert source.count(marker)==1
    overlay="overlay="+repr(payload())+"\nfor name,item in overlay.items():\n p=source/name\n assert not p.exists()\n raw=item['text'].encode('utf8')\n assert hashlib.sha256(raw).hexdigest()==item['sha256']\n p.parent.mkdir(parents=True,exist_ok=True)\n with p.open('xb') as f:f.write(raw)\n"
    source=source.replace(marker,overlay+marker)
    assert source.count('contact_deploy052.entry')==1
    source=source.replace('contact_deploy052.entry','contact_deploy062.entry')
    compile(source,'contact062','exec')
    nb['cells'][0]['source']=source.splitlines(keepends=True)
    return nb

def configured():
    spec=importlib.util.spec_from_file_location('research.act_continuation_20261027.contact_deploy055._suffix062_core',continuation.__file__)
    core=importlib.util.module_from_spec(spec);spec.loader.exec_module(core)
    core.BASE=BASE;core.ACCESS=ACCESS;core.REF=REF;core.make_notebook=notebook
    m=core.configured();old_boundary=m.boundary
    original_fields=m.fields
    def fields():
        request=original_fields()
        request.update(slug=REF,new_title=REF.split('/')[-1])
        return request
    m.fields=fields
    def boundary():
        old_boundary();payload()
        result=m.read(ROOT/'reports/project_status_20261028/act_contact_observe057/release001/RESULT.json')
        if result['kernel_id']!=141356124 or not result['kernel_terminal_verified']:raise ValueError('PREDECESSOR_TERMINAL_REQUIRED')
    m.boundary=boundary
    def prepare():
        boundary();m.configured().bootstrap().protected_new(BASE)
        m.save(BASE/'PLAN.json',dict(source_sha256=m.ARCHIVE_SHA,source_binding_sha256=m.sha(m.SOURCE/'BINDING.json'),science_plan_sha256=m.sha(PLAN),source_original_science_plan_sha256=m.PLAN_SHA,ref=REF,total_seconds=1200,setup_seconds=900,replay_seconds=180,closeout_seconds=120,enable_gpu=False,enable_tpu=False,automatic_replay=False,overlay_sha256={k:v['sha256'] for k,v in payload().items()},authority='USER_STANDING_EXPERIMENT_AUTHORIZATION_20261016'))
        return dict(status='PREPARED_SUFFIX060_NO_PROVIDER',ref=REF)
    m.prepare=prepare
    def render():
        boundary();a=m.access_binding();d=BASE/'rendered';d.mkdir(exist_ok=False)
        old_binding=m.read(continuation.prior.BASE/'rendered/input/BINDING.json')
        m.save(d/'act019_cloud026.ipynb',notebook(old_binding,a))
        p=BASE/'source-publication';p.mkdir(exist_ok=False)
        m.save(p/'READBACK.json',m.read(continuation.prior.BASE/'source-publication/READBACK.json'))
        m.save(BASE/'SUCCESSOR.json',dict(predecessor_kernel=141356124,predecessor_version=1,prior_accepted_controls=127,prior_executed_controls=128,new_max_controls=942,cumulative_max_controls=1070,original_stop_retained=True,science_plan_sha256=m.sha(PLAN),source_republished=False))
        m.check(require_live=True)
        return dict(status='RENDERED_SUFFIX060',ref=REF)
    m.render=render
    original_observer=m.observer
    def observer():
        obs=original_observer()
        if '^contact052/' not in obs.OUTPUT_CODE:raise ValueError('OUTPUT_ADAPTER_DRIFT')
        obs.OUTPUT_CODE=obs.OUTPUT_CODE.replace('^contact052/','^contact060/')
        return obs
    m.observer=observer
    core.configured=lambda:m
    return core,m

if __name__=='__main__':
    try:
        core,m=configured();print(json.dumps(core.main()))
    except Exception as e:
        print(json.dumps(continuation.prior.original.failure(e)));raise SystemExit(1) from None
