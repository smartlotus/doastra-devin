"""Offline byte acceptance plus original038 analysis; never a release claim."""
import argparse
import json
from pathlib import Path,PurePosixPath
import tarfile
from .entry import CAP,PLAN_SHA,ROOT,REPORT,OUTPUT_PATTERN,read,sha,save
from research.act_continuation_20261027.execution036.observe import verify_source

def extract(archive,record,destination):
    destination=Path(destination)
    if record['cap_bytes']!=CAP or record['measurement_bytes']>CAP or record['model_payloads_included'] is not False:raise ValueError('MEASUREMENT_CAP')
    if sha(archive)!=record['archive_sha256'] or Path(archive).stat().st_size!=record['archive_bytes']:raise ValueError('ARCHIVE_BYTES')
    rows={r['path']:r for r in record['files']}
    if len(rows)!=len(record['files']) or sum(r['bytes'] for r in rows.values())!=record['measurement_bytes']:raise ValueError('ARCHIVE_INVENTORY')
    if any(not OUTPUT_PATTERN.fullmatch(name) for name in rows):raise ValueError('NON_MEASUREMENT_MEMBER')
    destination.mkdir(parents=True,exist_ok=False);seen=set()
    with tarfile.open(archive) as tar:
        for m in tar:
            p=PurePosixPath(m.name)
            if not m.isfile() or m.name not in rows or m.name in seen or p.is_absolute() or '..' in p.parts or '\\' in m.name or ':' in m.name or p.as_posix()!=m.name:raise ValueError('UNSAFE_OR_UNBOUND_MEMBER')
            row=rows[m.name]
            if m.size!=row['bytes']:raise ValueError('MEMBER_SIZE')
            target=destination/m.name;target.parent.mkdir(parents=True,exist_ok=True)
            with tar.extractfile(m) as src,target.open('xb') as out:
                import shutil
                shutil.copyfileobj(src,out)
            if sha(target)!=row['sha256']:raise ValueError('MEMBER_SHA')
            seen.add(m.name)
    if seen!=set(rows):raise ValueError('MISSING_MEMBER')
    inventory=read(destination/'INVENTORY.json')['files']
    if {r['path']:r for r in inventory}!={k:v for k,v in rows.items() if k!='INVENTORY.json'}:raise ValueError('ORIGINAL_WORKER_INVENTORY_DIFFERS')
    return destination

def accept(observation,destination):
    from .root import BASE
    from research.act_continuation_20261027.feedback038.collect import verify_plan
    from research.act_continuation_20261027.feedback038.analyze import analyze
    observation=Path(observation);destination=Path(destination)
    submission=read(BASE/'submission/ACTUAL_SAVE_RESPONSE.json');intent=read(BASE/'submission/INTENT.json')
    notebook=BASE/'rendered/act019_cloud026.ipynb'
    if sha(notebook)!=intent['notebook_sha256'] or sha(BASE/'PLAN.json')!=intent['plan_sha256']:raise ValueError('ORIGINAL_SUBMITTED_BYTES')
    source_evidence=verify_source(read(observation/'SOURCE.json'),submission,read(notebook))
    if str(read(observation/'TERMINAL.json')['provider']['status']).upper()!='COMPLETE':raise ValueError('PROVIDER_NOT_COMPLETE')
    # SDK paths can retain folders or flatten: identify one exact named receipt,
    # then require all companion artifacts in that same directory.
    found=list((observation/'output').rglob('ARCHIVE.json'))
    if len(found)!=1:raise ValueError('UNIQUE_ARCHIVE_REQUIRED')
    output=found[0].parent
    if any(p.is_symlink() or not p.is_file() for p in output.iterdir()) or sum(p.stat().st_size for p in output.iterdir())>CAP:raise ValueError('ACTUAL_RETURN_OUTPUT_CAP')
    if read(output/'NOTEBOOK_TERMINAL.json')['status']!='WORKER_EXITED':raise ValueError('NOTEBOOK_NOT_CLEAN')
    verify_plan(ROOT/REPORT/'PLAN.json',PLAN_SHA)
    destination.mkdir(parents=True,exist_ok=False)
    extract(output/'MEASUREMENT.tar',read(output/'ARCHIVE.json'),destination/'measurement')
    result=analyze(destination/'measurement',ROOT/REPORT/'PLAN.json')
    save(destination/'SCIENTIFIC_READBACK.json',result)
    save(destination/'ACCEPTED.json',dict(status='SOURCE_BYTES_AND_SIX_REAL_WINDOWS_VERIFIED',source=source_evidence,
        notebook_sha256=sha(notebook),archive_sha256=sha(output/'MEASUREMENT.tar'),plan_sha256=PLAN_SHA,
        controls=sum(c['controls'] for c in result['cases']),provider_release_verified=False,
        diagnostic_180_cap_is_not_task_failure=True,expert_labels_created=0,causal_h1_benefit_claimed=False))
    return read(destination/'ACCEPTED.json')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--observation',required=True);p.add_argument('--destination',required=True);a=p.parse_args()
    print(json.dumps(accept(a.observation,a.destination)))
