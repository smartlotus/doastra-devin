"""Thin bounded calls to the public Drive CLI; no mount or OAuth ownership."""
from pathlib import Path
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import time

PROVIDER_TIER='PROVIDER_API_FULL_BYTE_SHA256_READBACK'


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024**2),b''):h.update(block)
    return h.hexdigest()


class PublicDrive:
    def __init__(self,base,contract,runner=subprocess.run):
        self.base=Path(base).resolve();self.c=contract;self.runner=runner
        self.storage=contract['storage']
        if self.storage['kind']!='PUBLIC_DRIVE_API_V1':raise ValueError('Public API transport required; no mount fallback')
        self.script=(self.base/'source'/self.storage['source_file']).resolve()
        self.script.relative_to((self.base/'source').resolve())
        if sha(self.script)!=self.storage['source_sha256']:raise ValueError('Public transport source drift')
        self.namespace=self.base/'DRIVE_NAMESPACE_CAN.json'
        if sha(self.namespace)!=self.storage['namespace_sha256']:raise ValueError('Namespace manifest differs')
        namespace=json.loads(self.namespace.read_text())
        if namespace.get('schema')!='doastra.drive.namespace.v1' or namespace.get('line')!='can':raise ValueError('Only existing Can namespace admitted')
        self.parent_id=namespace['parent_id']
        self.token=Path(os.environ['CAN_ACCESS_TOKEN_FILE']).resolve()
        if self.token.is_relative_to((self.base/'source').resolve()):raise ValueError('Credential must not be in a source package')

    def token_ready(self,until):
        if self.token.stat().st_size>16384:raise ValueError('Bounded access-only credential required')
        value=json.loads(self.token.read_text(encoding='utf-8-sig'))
        if set(value)!={'access_token','expires_at_epoch','scopes'}:raise ValueError('No master refresh/client credentials permitted on VM')
        expiry=value['expires_at_epoch']
        if isinstance(expiry,bool) or not isinstance(expiry,(int,float)) or not math.isfinite(expiry):raise ValueError('Finite access expiry required')
        required={'https://www.googleapis.com/auth/drive.readonly','https://www.googleapis.com/auth/drive.file'}
        if not isinstance(value['scopes'],list) or not required<=set(value['scopes']):raise ValueError('Existing public credential scopes required')
        if not isinstance(value['access_token'],str) or not value['access_token']:raise ValueError('Access credential missing')
        if value['expires_at_epoch']<=until+60:raise ValueError('SHORT_TOKEN_RENEWAL_REQUIRED_BEFORE_UNIT')

    def command(self,args,deadline):
        seconds=min(600,int(deadline-time.time()))
        if seconds<1:raise TimeoutError('Public transfer deadline')
        self.token_ready(time.time()+seconds)
        cmd=[sys.executable,'-B',str(self.script),'--max-seconds',str(seconds),'--short-token',str(self.token),*args]
        try:p=self.runner(cmd,cwd=self.base,capture_output=True,text=True,timeout=seconds+5)
        except subprocess.TimeoutExpired:raise TimeoutError('PUBLIC_TRANSFER_TIMEOUT_RECONCILE_SAME_GENERATION_NO_REPLAY') from None
        try:result=json.loads(p.stdout.strip().splitlines()[-1])
        except (IndexError,json.JSONDecodeError):raise RuntimeError('PUBLIC_TRANSPORT_RESULT_UNAVAILABLE_NO_SECRET_OUTPUT') from None
        if p.returncode:
            reason=result.get('reason','FAILED')
            if not isinstance(reason,str) or not re.fullmatch(r'[A-Z0-9_:-]{1,160}',reason):reason='DETAIL_REDACTED'
            raise RuntimeError('PUBLIC_TRANSPORT_'+reason)
        return result

    def bind(self,deadline):
        receipt=self.command(['import-namespace','--line','can','--manifest',str(self.namespace),'--sha256',self.storage['namespace_sha256']],deadline)
        if receipt.get('status')!='EXISTING_NAMESPACE_BOUND_NO_FOLDER_CREATE' or receipt.get('line')!='can' or receipt.get('parent_id')!=self.parent_id:raise ValueError('Existing Can namespace not bound')
        return receipt

    def put(self,path,generation,deadline):
        path=Path(path);h=sha(path);size=path.stat().st_size
        if size>self.c['output_bytes']+1024**2:raise ValueError('Output transfer cap')
        result=self.command(['put','--line','can','--generation',generation,'--source',str(path),'--sha256',h,'--max-bytes',str(size)],deadline)
        if result.get('tier')!=PROVIDER_TIER or result.get('bytes')!=size or result.get('sha256')!=h or result.get('line')!='can' or result.get('parent_id')!=self.parent_id:raise ValueError('Independent provider full readback required')
        return dict(status='PROVIDER_API_COMMITTED',tier=PROVIDER_TIER,provider_readback=True,
                    bytes=size,sha256=h,file_id=result['file_id'],parent_id=result['parent_id'],generation=generation,provider_receipt=result,epoch=time.time())

    def environment(self,target,deadline):
        expected=self.storage['environment']
        if expected['bytes']!=365117440 or expected['sha256']!='db1accf72b29bcec5a89008f8d3edd48170f17a1b479070d34664e05400b9db2':raise ValueError('Exact existing environment input required')
        result=self.command(['get','--file-id',expected['file_id'],'--sha256',expected['sha256'],'--max-bytes',str(expected['bytes']),'--output',str(target)],deadline)
        if result.get('status')!='DOWNLOADED_PROVIDER_SHA256_VERIFIED' or result.get('bytes')!=expected['bytes'] or sha(target)!=expected['sha256']:raise ValueError('Existing environment download not verified')
        return result


def storage_probe(base,contract,runner=subprocess.run):
    base=Path(base);client=PublicDrive(base,contract,runner=runner)
    namespace=client.bind(contract['restore_deadline_epoch'])
    p=base/'storage_probe.bin';payload=b'Can construction diagnostic fresh VM public Drive provider probe\n'
    with p.open('xb') as f:f.write(payload);f.flush();os.fsync(f.fileno())
    receipt=client.put(p,'can-construction-v1-probe',contract['restore_deadline_epoch'])
    proof=dict(status='CURRENT_VM_PROVIDER_STORAGE_PROBE_PASS',bytes=len(payload),sha256=sha(p),namespace=namespace,receipt=receipt)
    with (base/'STORAGE_PROBE.json').open('x') as f:json.dump(proof,f,indent=2);f.flush();os.fsync(f.fileno())
    return proof
