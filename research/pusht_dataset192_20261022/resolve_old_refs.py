"""Read-only provider indexing of original112 archives; never promote late extras."""
from pathlib import Path
from hashlib import sha256
import importlib.util
import json
import tarfile
import time
from research.pusht_min_train_20261021.windows_route_r6 import plain_session

ROOT=Path(__file__).resolve().parents[2]


def run():
    c=json.loads((ROOT/'plans/pusht_data_extension_20261022/EXECUTION_CONTRACT.json').read_text())
    spec=importlib.util.spec_from_file_location('old_refs_readonly',ROOT/c['transport_path'])
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    access=ROOT/'.runtime/pusht_min_train_20261021/private/bootstrap_access.json'
    def get(params):
        for attempt in range(3):
            session=plain_session();response=None
            try:
                api=module.DriveAPI(module.ShortAuth(access),session=session)
                response=api.request('GET',module.API+'files',params=params)
                return response.json()
            except Exception:
                if attempt==2:raise
                time.sleep(1)
            finally:
                if response is not None:response.close()
                session.close()
    metadata=ROOT/'reports/pusht_round2_20261020_v1/TERMINAL_METADATA_20261021.tar'
    commits={}
    with tarfile.open(metadata) as tf:
        receipt=json.load(tf.extractfile('READBACK_RECEIPT.json'))
        inventory={v['name']:v for v in receipt['inventory']}
        for member in tf:
            if not member.name.endswith('.COMMITTED.json'):continue
            raw=tf.extractfile(member).read()
            if sha256(raw).hexdigest()!=inventory[member.name]['sha256']:raise ValueError('Original commit metadata differs')
            value=json.loads(raw);commits[value['archive']]=value
    if len(commits)!=112:raise ValueError('Original112 raw commits required')
    parent='root';path=[]
    for name in ('doastra_round2','mainline_pusht','cohort_a9136da136ec8dea','collection'):
        page=get(dict(q=f"'{parent}' in parents and name = '{name}' and trashed = false",fields='nextPageToken,files(id,name,mimeType)',pageSize=1000))
        rows=page.get('files',[])
        if page.get('nextPageToken') or len(rows)!=1 or rows[0]['mimeType']!='application/vnd.google-apps.folder':
            raise ValueError('Original path missing/ambiguous; no guessed folder')
        parent=rows[0]['id'];path.append(dict(name=name,id=parent))
    files=[];page_token=None;seen=set()
    while True:
        params=dict(q=f"'{parent}' in parents and trashed = false",fields='nextPageToken,files(id,name,size,sha256Checksum,mimeType)',pageSize=1000)
        if page_token:params['pageToken']=page_token
        page=get(params);files.extend(page.get('files',[]));page_token=page.get('nextPageToken')
        if not page_token:break
        if page_token in seen:raise ValueError('Repeated provider page token')
        seen.add(page_token)
    references={}
    for name,commit in commits.items():
        rows=[value for value in files if value['name']==name]
        if len(rows)!=1:raise ValueError('Original raw archive missing/ambiguous: '+name)
        value=rows[0]
        if int(value.get('size',-1))!=commit['bytes'] or value.get('sha256Checksum',commit['sha256'])!=commit['sha256']:
            raise ValueError('Provider metadata differs from original commit: '+name)
        references[str(commit['row']['root'])]=dict(file_id=value['id'],sha256=commit['sha256'],bytes=commit['bytes'],
            archive=name,source_contract=commit['row']['source_contract'],
            tier='UNIQUE_PROVIDER_METADATA_BINDING_NOT_FULL_CONTENT_READBACK',original_commit=commit)
    extra=[dict(name=v['name'],file_id=v['id']) for v in files if v['name'].endswith('.tar') and v['name'] not in commits]
    result=dict(status='ORIGINAL112_PROVIDER_REFS_RESOLVED_READ_ONLY',path=path,references=references,
        additional_unadmitted_archives=extra,metadata_tar_sha256=sha256(metadata.read_bytes()).hexdigest(),
        future_selected_archive_full_SHA_required=True,old_dispositions_changed=False,new_VM_or_native_calls=0,observed_wall=time.time())
    report=ROOT/'reports/pusht_dataset192_20261022';report.mkdir(exist_ok=True)
    (report/'OLD112_PROVIDER_REFS.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')
    print(json.dumps(dict(status=result['status'],resolved=len(references),unadmitted_extras=len(extra),new_VM_or_native_calls=0)))


if __name__=='__main__':run()
