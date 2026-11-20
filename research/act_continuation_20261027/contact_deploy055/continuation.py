"""Technical successor057: reuse verified source052, renew access separately.

No provider effect at import. No source publication or automatic retry command.
"""
import argparse
import importlib.util
import json
from pathlib import Path
import shutil
import types
from research.act_continuation_20261027.contact_control053 import root as prior
from .notebook import notebook as fixed_notebook

BASE=prior.ROOT/'.runtime/act_contact_control057'
ACCESS='lotus30/act-contact-access057'
REF='lotus30/act-contact-cpu057'

def make_notebook(original_binding,access):
    nb=fixed_notebook(original_binding)
    text=''.join(nb['cells'][0]['source'])
    marker="assert binding['access'] is not None, 'Root must render fresh public access binding before publication'"
    assert text.count(marker)==1
    # Mounted original BINDING bytes are still checked first. Only the new
    # notebook-bound public grant descriptor changes; no token is embedded.
    text=text.replace(marker,"binding['access']="+repr(access)+'\n'+marker)
    nb['cells'][0]['source']=text.splitlines(keepends=True)
    compile(text,'contact057','exec')
    return nb

def configured():
    spec=importlib.util.spec_from_file_location('_cpu057',prior.__file__)
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    m.BASE=BASE;m.ACCESS=ACCESS;m.REF=REF;m.READBACK=BASE/'bootstrap/private/READBACK.json'
    original_binding=prior.read(prior.BASE/'rendered/input/BINDING.json')
    old_stage=prior.read(prior.BASE/'rendered/STAGING.json')
    old_readback=prior.read(prior.BASE/'source-publication/READBACK.json')
    release=prior.read(prior.ROOT/'reports/project_status_20261028/act_contact_reconcile054/release001/RESULT.json')
    assert release['kernel_id']==141351252 and release['provider_status']=='ERROR' and release['kernel_terminal_verified']
    assert old_readback['full_byte_readback_verified'] and old_readback['private'] and old_readback['ref']==prior.INPUT+'/1'
    original_boundary=m.boundary
    def boundary():
        original_boundary()
        if shutil.disk_usage(prior.ROOT).free<3*1024**3:raise RuntimeError('DISK_FLOOR')
        if prior.sha(prior.BASE/'rendered/input/BINDING.json')!=old_readback['files']['BINDING.json']['sha256']:raise ValueError('ORIGINAL_BINDING_CHANGED')
    m.boundary=boundary
    def expected():return make_notebook(original_binding,m.access_binding())
    def check(*,require_live=False):
        boundary()
        m.access_binding(require_live)
        nb=prior.read(BASE/'rendered/act019_cloud026.ipynb')
        # For post-expiry observation use original057 notebook identity only;
        # submission and rendering always require live access.
        a=m.access_binding(require_live)
        if nb!=make_notebook(original_binding,a):raise ValueError('NOTEBOOK_CHANGED')
        return dict(files=old_stage['files'],notebook_sha256=prior.sha(BASE/'rendered/act019_cloud026.ipynb'))
    m.check=check
    def fields():
        check(require_live=True)
        request=prior.build.request(expected(),m.access_binding())
        request.update(slug=REF,new_title='act-contact-cpu057')
        return request
    m.fields=fields
    def render():
        boundary();nb=expected();d=BASE/'rendered';d.mkdir(exist_ok=False)
        prior.save(d/'act019_cloud026.ipynb',nb)
        p=BASE/'source-publication';p.mkdir(exist_ok=False)
        prior.save(p/'READBACK.json',old_readback)
        prior.save(BASE/'TECHNICAL_SUCCESSOR.json',dict(predecessor_kernel=141351252,predecessor_version=1,predecessor_status='ERROR',reason='Missing temporary parent before native replay',source_republished=False,source_ref=prior.INPUT+'/1',science_plan_sha256=prior.PLAN_SHA,original_costs_retained=True,cpu_session_release_of_predecessor='UNCONFIRMED'))
        check(require_live=True)
        return dict(status='RENDERED_REUSING_VERIFIED_SOURCE052',ref=REF)
    m.render=render
    return m

def main():
    p=argparse.ArgumentParser();p.add_argument('command',choices=['prepare','access-create','access-readback','render','submit','observe','release'])
    for k in ('access','staging','readback','temporary','destination'):p.add_argument('--'+k)
    a=p.parse_args();m=configured()
    if a.command in ('prepare','render'):return getattr(m,a.command)()
    if a.command=='observe':return m.observer().observe(BASE/'submission/ACTUAL_SAVE_RESPONSE.json',BASE/'submission/DISPATCH_CLOCK.json',a.destination)
    if a.command=='release':return m.release(a.destination)
    m.boundary();b=m.configured().bootstrap()
    if a.command=='access-create':
        if not all((a.access,a.staging,a.readback,a.temporary)):raise ValueError('Explicit protected paths required')
        b.payload('private',a.access)
    from research.kaggle_adapter_20261024.account import authenticated_api
    with b.quiet():api=authenticated_api()
    if a.command=='access-create':return b.create_once(api,'private',a.staging,a.readback,a.temporary,a.access)
    if a.command=='access-readback':return b.readback(api,'private')
    return m.submit(api)

if __name__=='__main__':
    try:print(json.dumps(main()))
    except Exception as e:print(json.dumps(prior.original.failure(e)));raise SystemExit(1) from None
