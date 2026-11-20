"""Offline039 source sealing; no credential, provider or scientific calls."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import tarfile
from research.act_continuation_20261027.cloud026.build import safe,BOOTSTRAP
from .entry import ROOT,PLAN_SHA,CATALOG,REPORT

BASE=ROOT/'reports/project_status_20261028/act_cloud026/build002/source026.bin'
BASE_SHA='c17e66918c10d7a773a92405ca4cc2c7831823db3b24fc3bbcbe2ad66f2627ee'
OUT=ROOT/'reports/project_status_20261028/act_feedback_deploy039'

def sha(raw):return hashlib.sha256(raw).hexdigest()

def build(destination):
    destination=Path(destination)
    if sha(BASE.read_bytes())!=BASE_SHA:raise ValueError('ORIGINAL037_SOURCE_BYTES')
    if sha((ROOT/REPORT/'PLAN.json').read_bytes())!=PLAN_SHA:raise ValueError('FROZEN038_PLAN')
    members={}
    with tarfile.open(BASE) as tar:
        for m in tar:
            safe(m.name)
            if not m.isfile() or m.name in members:raise ValueError('ORIGINAL_SOURCE_MEMBER')
            members[m.name]=tar.extractfile(m).read()
    additions=[CATALOG,REPORT+'/PLAN.json',REPORT+'/HISTORICAL_PREFIX.json',
        'research/act_continuation_20261027/feedback038/prepare.py',
        'research/act_continuation_20261027/feedback038/collect.py',
        'research/act_continuation_20261027/feedback038/analyze.py',
        'research/act_continuation_20261027/feedback_deploy039/entry.py',
        'research/act_time_20261021/formal_native.py',
        'research/pusht_act_pool_20261021/portable_unit/vendor_data.py',
        'research/pusht_formal_eval_20261024/restore_environment.py',
        'research/pusht_dataset192_cloud_20261022/common.py',
        'research/act_time_kaggle_20261026/revision007_launch/bootstrap.py']
    for name in additions:
        raw=(ROOT/name).read_bytes()
        if name in members and members[name]!=raw:raise ValueError('FROZEN_SOURCE_COLLISION')
        members[name]=raw
    plan=json.loads(members[REPORT+'/PLAN.json'])
    for name,digest in plan['source_sha256'].items():
        if name not in members or sha(members[name])!=digest:raise ValueError('FROZEN038_SOURCE_MISSING_OR_CHANGED: '+name)
    destination.mkdir(parents=True,exist_ok=False)
    with tarfile.open(destination/'source026.bin','w') as tar:
        for name,raw in sorted(members.items()):
            info=tarfile.TarInfo(name);info.size=len(raw);info.mode=0o644;info.mtime=0;tar.addfile(info,io.BytesIO(raw))
    raw=(destination/'source026.bin').read_bytes()
    binding=dict(schema='ACT_FEEDBACK039_SOURCE_V1',archive_sha256=sha(raw),archive_bytes=len(raw),members={k:sha(v) for k,v in sorted(members.items())},
        predecessor_source_sha256=BASE_SHA,plan038_sha256=PLAN_SHA,
        environment_dataset='lotus30/doastra-original-cp313-environment-20261024-v2/1',
        environment_manifest_sha256='008c68fb8cbf2ba08c103d5770bafb1138259768b409dcbe286d4e78fa192c0c',
        additional_datasets=['lotus30/doastra-act-time-formal36-bound-20261025-v7/1','lotus30/act-exact-runtime-cpu001-input/1'],
        total_seconds=2400,setup_seconds=900,inference_seconds=900,closeout_min_seconds=600)
    (destination/'BINDING026.json').write_text(json.dumps(binding,indent=2)+'\n',encoding='utf8')
    return binding

def code(binding_sha):
    # Keep audited026 extraction/path/hash guards; change only task routing.
    body=BOOTSTRAP.replace('act019_source026','act_feedback039_source').replace('act019_runtime026','act_feedback039_runtime').replace('act019_results026','act_feedback039')
    body=body.replace('from research.act_continuation_20261027.cloud026.entry import notebook_main','from research.act_continuation_20261027.feedback_deploy039.entry import notebook_main')
    result='BINDING_SHA='+repr(binding_sha)+'\nENV_SHA='+repr('008c68fb8cbf2ba08c103d5770bafb1138259768b409dcbe286d4e78fa192c0c')+'\n'+body
    compile(result,'ACT039','exec');return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--destination',default=str(OUT/'build003'));a=p.parse_args()
    b=build(a.destination);print(json.dumps(dict(status='SEALED_NOT_RENDERED_OR_RUN',source_sha256=b['archive_sha256'],provider_calls=0,native_calls=0)))
