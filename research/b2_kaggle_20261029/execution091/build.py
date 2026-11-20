"""Build only the explicit deployment closure; no provider/model/install action."""
import hashlib,json,zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
HERE=Path(__file__).resolve().parent
OUT=ROOT/'reports/b2_kaggle_20261029/execution091'
INDEX='DEPLOYMENT091_FILES.json'
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def build():
    binding=json.loads((HERE/'SOURCE_BINDING.json').read_bytes())
    for name,expected in binding.items():
        assert sha(ROOT/name)==expected, name
    names=sorted(set(binding)|{str((HERE/name).relative_to(ROOT)).replace('\\','/') for name in ('execute.py','SOURCE_BINDING.json','ROOT_RECEIPT_TEMPLATE.json')})
    rows={name:dict(bytes=(ROOT/name).stat().st_size,sha256=sha(ROOT/name)) for name in names}
    index=json.dumps(rows,indent=2).encode('utf8')
    members=dict(rows)
    members[INDEX]=dict(bytes=len(index),sha256=hashlib.sha256(index).hexdigest())
    capsule=OUT/'EXECUTION091.zip'
    staging=OUT/'EXECUTION091.zip.building'
    with zipfile.ZipFile(staging,'x',compression=zipfile.ZIP_DEFLATED) as z:
        for name in names: z.write(ROOT/name,name)
        z.writestr(INDEX,index)
    with zipfile.ZipFile(staging) as z:
        assert z.testzip() is None
        assert sorted(z.namelist())==sorted(members), 'zip members differ from published manifest'
        for name,row in members.items():
            raw=z.read(name)
            assert len(raw)==row['bytes'] and hashlib.sha256(raw).hexdigest()==row['sha256'], name
    staging.replace(capsule)
    receipt=dict(status='OFFLINE_DEPLOYMENT_CLOSURE_VERIFIED_NOT_LIVE',members=members,zip_bytes=capsule.stat().st_size,zip_sha256=sha(capsule),provider_calls=0,model_calls=0)
    (OUT/'PACKAGE.json').write_text(json.dumps(receipt,indent=2),encoding='utf8')
    return receipt
if __name__=='__main__': print(json.dumps(build()))
