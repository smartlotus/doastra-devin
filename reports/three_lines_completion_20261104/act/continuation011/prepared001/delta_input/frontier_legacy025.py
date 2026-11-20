"""Root-accepted full-byte original committed frontier. No provider/model/native I/O."""
import hashlib
import io
import json
from pathlib import Path,PurePosixPath
import tarfile
PARENT='1Ss9vx_ny_PLJc7ZaIiZV7fQJS0HwMaTr'
TIER='PROVIDER_API_FULL_BYTE_SHA256_READBACK'
def sha(raw):return hashlib.sha256(raw).hexdigest()
def digest(value):return sha(json.dumps(value,sort_keys=True,allow_nan=False).encode())
def read(path):return json.loads(Path(path).read_bytes())
def checked(base,ref):
    name=PurePosixPath(ref['path'])
    if name.is_absolute() or '..' in name.parts or '\\' in ref['path']:raise ValueError('Relative bound frontier input required')
    p=Path(base).joinpath(*name.parts);p.resolve().relative_to(Path(base).resolve())
    raw=p.read_bytes()
    if len(raw)!=ref['bytes'] or sha(raw)!=ref['sha256']:raise ValueError('Frontier source bytes differ')
    return raw

def members(raw):
    values={}
    with tarfile.open(fileobj=io.BytesIO(raw)) as tf:
        for m in tf:
            p=PurePosixPath(m.name)
            if not m.isfile() or p.is_absolute() or '..' in p.parts or '\\' in m.name or m.name in values:raise ValueError('Unsafe frontier archive')
            values[m.name]=tf.extractfile(m).read()
    return values

def proof(raw,p,generation):
    expected=dict(tier=TIER,parent_id=PARENT,line='mainline',generation=generation,sha256=sha(raw),bytes=len(raw))
    if any(p.get(k)!=v for k,v in expected.items()) or not p.get('file_id'):raise ValueError('Actual original Store full-byte proof required')

def load(base,manifest_ref,acceptance_ref,contract,eligible,source_packet_sha256,original_source):
    raw=checked(base,manifest_ref);manifest=json.loads(raw);accept=json.loads(checked(base,acceptance_ref))
    if (manifest.get('schema')!='ACT_COMMITTED_FRONTIER002' or accept.get('status')!='ROOT_ACCEPTED_COMMITTED_FRONTIER002'
        or accept.get('frontier_sha256')!=sha(raw) or accept.get('source_packet_sha256')!=source_packet_sha256
        or accept.get('original_contract_sha256')!=digest(contract)
        or accept.get('all_known_attempts_closed') is not True or accept.get('unresolved_open_or_unknown')!=[]
        or accept.get('full_byte_readback_verified') is not True
        or manifest.get('original_contract_sha256')!=digest(contract)
        or manifest.get('source_packet_sha256')!=source_packet_sha256
        or manifest.get('unresolved_open_or_unknown')!=[]):raise ValueError('Explicit current Root closure/source/readback acceptance required')
    entries=manifest.get('committed');result={};costs=dict(controls=0,physics_steps=0,neural_queries=0)
    if not isinstance(entries,list) or [e['unit'] for e in entries]!=eligible[:len(entries)]:raise ValueError('Committed exact original eligible prefix required')
    for e in entries:
        if e.get('kind') == 'PARTIAL_BATCH_RECOVERY':
            recovery=json.loads(checked(base,e['recovery']))
            if not set(recovery.get('completed_selected',[e['unit']]))<=set(accept['committed_units']):raise ValueError('Partial batch has an unaccounted completed attempt')
            files = recovered(base,e,contract,source_packet_sha256,original_source)
            row=json.loads(files['RESULT.json'])
            for target,counter in (('controls','control_entered'),('physics_steps','physics_reserved'),('neural_queries','query_entered')):
                costs[target]+=row['counters'][counter]
            result[e['unit']]=files
            continue
        unit=e['unit'];contract_sha=digest(contract);terminal_raw=checked(base,e['terminal']['object'])
        terminal=members(terminal_raw);scope=json.loads(terminal['FORMAL_SCOPE.json'])
        proof(terminal_raw,e['terminal']['proof'],'act-cli-formal001-terminal-'+digest(scope))
        episode_opens=[n[:-len('OPEN.json')] for n in terminal if n.startswith('work/evaluation/episodes/') and n.endswith('/OPEN.json')]
        if any(prefix+'COMMIT.json' not in terminal for prefix in episode_opens):raise ValueError('Terminal has unresolved original OPEN; no successor')
        if (scope.get('source')!=original_source or scope['formal_batch'].get('root_admission',{}).get('source_packet_sha256')!=source_packet_sha256
            or scope.get('original_contract_sha256')!=contract_sha or unit not in scope['formal_batch']['selected']):raise ValueError('Original terminal scope/selection differs')
        prefix='work/evaluation/episodes/'+digest(unit)+'/'
        files={k[len(prefix):]:v for k,v in terminal.items() if k.startswith(prefix)}
        if 'COMMIT.json' not in files:raise ValueError('OPEN without original COMMIT cannot inherit')
        commit=json.loads(files['COMMIT.json'])
        from research.pusht_formal_eval_20261024.persistence import FILES
        if set(commit.get('files',{}))!=(set(FILES)-{'OPEN.json'})|{'PROVIDER.json'}:raise ValueError('Complete original COMMIT file inventory required')
        if commit.get('unit')!=unit or commit.get('contract_sha256')!=contract_sha:raise ValueError('Original COMMIT identity differs')
        for name,h in commit['files'].items():
            if PurePosixPath(name).name!=name or sha(files[name])!=h:raise ValueError('Original COMMIT content differs')
        result_raw=checked(base,e['result']['object']);open_raw=checked(base,e['open']['object'])
        proof(result_raw,e['result']['proof'],'eval384_'+digest([contract_sha,unit,'RESULT']))
        proof(open_raw,e['open']['proof'],'eval384_'+digest([contract_sha,unit,'OPEN']))
        archive=members(result_raw)
        from research.pusht_formal_eval_20261024.persistence import FILES
        if set(archive)!=set(FILES) or any(files.get(k)!=v for k,v in archive.items()):raise ValueError('Original external result archive bytes differ')
        if open_raw!=files['OPEN.json'] or json.loads(open_raw)!=dict(unit=unit,contract_sha256=contract_sha,status='OPEN'):raise ValueError('Original external OPEN differs')
        if json.loads(files['PROVIDER.json'])!=e['result']['proof'] or json.loads(files['OPEN_PROVIDER.json'])!=e['open']['proof']:raise ValueError('Commit original provider receipts differ')
        row=json.loads(files['RESULT.json']);committed_row=dict(row,status=commit['outcome'])
        if commit['row']!=committed_row or row.get('id')!=unit or row.get('outcome')!=commit['outcome'] or row.get('success')!=(commit['outcome']=='SUCCESS'):raise ValueError('Original result/outcome differs')
        if commit['outcome'] not in ('SUCCESS','FAILURE','INVALID_INITIAL'):raise ValueError('UNKNOWN cannot inherit')
        for target,counter,cap in (('controls','control_entered',1000),('physics_steps','physics_reserved',50000),('neural_queries','query_entered',167)):
            n=row['counters'].get(counter)
            if type(n) is not int or not 0<=n<=cap:raise ValueError('Original bounded cost differs')
            costs[target]+=n
        # Keep original bytes, never manufacture historical COMMITs.
        result[unit]=files
    if accept.get('committed_units')!=list(result):raise ValueError('Root exact accepted units differ')
    return result,costs,manifest

def install(evaluation,verified):
    enable_partial_ledger()
    from research.pusht_formal_eval_20261024.ledger import digest,Ledger
    evaluation=Path(evaluation)
    for unit,files in verified.items():
        d=evaluation/'episodes'/digest(unit);d.mkdir(parents=True,exist_ok=False)
        for name,raw in files.items():
            if PurePosixPath(name).name!=name:raise ValueError('Original regular episode files only')
            with (d/name).open('xb') as f:f.write(raw)

def recovered(base,e,contract,packet,source):
    """Explicit new Root recovery, never a historical COMMIT or clean terminal."""
    terminal=members(checked(base,e['terminal']['object']))
    scope=json.loads(terminal['FORMAL_SCOPE.json']);unit=e['unit'];prefix='work/evaluation/episodes/'+digest(unit)+'/'
    if scope['source']!=source or scope['original_contract_sha256']!=digest(contract) or scope['formal_batch']['root_admission']['source_packet_sha256']!=packet:
        raise ValueError('Recovered scope/source differs')
    recovery=json.loads(checked(base,e['recovery']))
    completed=recovery.get('completed_selected',[unit]);selected=scope['formal_batch']['selected']
    if not completed or completed!=selected[:len(completed)] or unit not in completed:raise ValueError('Recovery must preserve exact completed selected prefix')
    folders={n.split('/')[3] for n in terminal if n.startswith('work/evaluation/episodes/')}
    if folders!={digest(u) for u in completed}:raise ValueError('Unexpected partial batch attempt')
    if any('work/evaluation/episodes/'+digest(u)+'/COMMIT.json' not in terminal for u in completed[:-1]):raise ValueError('Only final attempted case may lack original COMMIT')
    original_commit_present=prefix+'COMMIT.json' in terminal
    wt=json.loads(terminal['work/WORKER_TERMINAL.json'])
    if wt['error_type'] is None or wt['status']!='FAILED_WITH_PRESERVED_EVIDENCE':raise ValueError('Original failed terminal must remain failed')
    result_raw=checked(base,e['result']['object']);archive=members(result_raw);opened=checked(base,e['open']['object'])
    from research.pusht_formal_eval_20261024.persistence import FILES
    if set(archive)!=set(FILES) or any(terminal.get(prefix+k)!=v for k,v in archive.items()):raise ValueError('Original partial result bytes differ')
    proof(result_raw,e['result']['proof'],'eval384_'+digest([digest(contract),unit,'RESULT']))
    proof(opened,e['open']['proof'],'eval384_'+digest([digest(contract),unit,'OPEN']))
    if opened!=archive['OPEN.json'] or json.loads(archive['OPEN_PROVIDER.json'])!=e['open']['proof']:raise ValueError('Recovered durable OPEN differs')
    row=json.loads(archive['RESULT.json']);q=json.loads(terminal['work/qualification/RESULT.json'])
    binding=contract['model_bindings'].get(row.get('model_id'),{})
    if any(row.get('identity',{}).get(k)!=binding.get(k) for k in ('model_id','dose','seed','step','checkpoint_sha256','normalization_sha256')):raise ValueError('Recovered original checkpoint identity differs')
    import numpy as np
    with np.load(io.BytesIO(archive['INITIAL_PIXELS.npz'])) as pixels:pixel_sha=sha(b''.join(pixels[k].tobytes() for k in ('cam_top','cam_side')))
    if row['initial_sha256']!=digest(json.loads(archive['INITIAL.json'])) or row['initial_pixels_sha256']!=pixel_sha:raise ValueError('Recovered initial state/pixels differ')
    if (row['id']!=unit or row['outcome'] not in ('SUCCESS','FAILURE') or row['success']!=(row['outcome']=='SUCCESS')
        or q['status']!='FOUR_MODEL_NATIVE_PREFIX_PASS' or q['counts']!=dict(query_entered=4,query_returned=4,served_action=4)):
        raise ValueError('Complete measured outcome and original qualification required')
    for counter,cap in (('control_entered',1000),('physics_reserved',50000),('query_entered',167)):
        n=row['counters'][counter]
        if type(n) is not int or not 0<n<=cap:raise ValueError('Recovered cost outside original cap')
    counters=row['counters']
    if (counters['control_entered']!=counters['control_returned'] or counters['physics_reserved']!=counters['physics_returned']
        or counters['query_entered']!=counters['query_returned'] or counters['served_action']!=row['steps']):raise ValueError('Recovered scientific calls not all returned')
    trajectory=json.loads(archive['TRAJECTORY.json']);states=trajectory['states']
    reached=lambda s:s['dxy']<=0.015 and s['yaw_error_deg']<=5
    if (len(trajectory['actions'])!=row['steps'] or len(states)!=row['steps']+1
        or len(trajectory['predictions'])!=row['counters']['query_entered']
        or trajectory['counters']!=row['counters']):raise ValueError('Original first-pose-reach trajectory differs')
    if row['outcome']=='SUCCESS':
        if row['truncated'] is not False or not reached(states[-1]) or any(reached(s) for s in states[:-1]):raise ValueError('Original first-pose success differs')
    elif row['steps']!=1000 or row['counters']['control_entered']!=1000 or any(reached(s) for s in states):raise ValueError('Measured failure requires full1000control horizon without success')
    request=recovery.get('result_request')
    if 'root_preservation_publication' in recovery:
        publication=recovery['root_preservation_publication']
        if (request is not None or original_commit_present
            or unit!='2036103205/target_x_p030/96_7102'
            or publication.get('status')!='ROOT_NEW_PRESERVATION_FULL_BYTES_VERIFIED020'
            or publication.get('schema')!='ACT019_ROOT_NEW_PRESERVATION_INTENT020'
            or publication.get('unit')!=unit or publication.get('scope_sha256')!=digest(scope)
            or publication.get('collection_sha256')!='3c2ff4d1758cb7fe83327a82198577ab780aed590a4090a85dda03ca7ee75387'
            or publication.get('original_terminal_sha256')!=e['terminal']['object']['sha256']
            or publication.get('result_archive')!=dict(bytes=len(result_raw),sha256=sha(result_raw))
            or sha(result_raw)!='f70ddf1e00571577cce97e119356abc8664956d4c05cf82d5c22743292ec9379'
            or publication.get('receipt')!=e['result']['proof']
            or publication.get('generation')!=e['result']['proof']['generation']
            or publication.get('original_publish_received') is not False
            or publication.get('original_resumable_session_exists') is not False
            or publication.get('new_storage_transaction') is not True
            or publication.get('scientific_replay') is not False
            or publication.get('original_provider_status')!='ERROR'
            or not isinstance(publication.get('intent_sha256'),str)
            or len(publication['intent_sha256'])!=64):
            raise ValueError('Explicit source-bound NEW Root preservation required')
        request_valid=True
    else:
        request_valid=(isinstance(request,dict) and request==dict(operation='publish',sequence=request.get('sequence'),body_sha256=sha(result_raw))
            and type(request.get('sequence')) is int and request['sequence']>=1)
    if (recovery.get('status')!='ROOT_ACCEPTED_PARTIAL_BATCH_RECOVERY' or recovery['unit']!=unit
        or recovery['provider_status']!='ERROR' or recovery['original_commit_present'] is not original_commit_present
        or recovery['original_terminal_sha256']!=e['terminal']['object']['sha256']
        or recovery['result_receipt']!=e['result']['proof'] or not request_valid
        or recovery['unexecuted_selected']!=selected[len(completed):]):raise ValueError('Explicit bound append-only recovery required')
    out=dict(archive)
    if original_commit_present:
        commit=json.loads(terminal[prefix+'COMMIT.json'])
        if commit['unit']!=unit or commit['contract_sha256']!=digest(contract) or commit['row']!=dict(row,status=row['outcome']) or commit['outcome']!=row['outcome']:raise ValueError('Original partial-batch COMMIT identity differs')
        if set(commit['files'])!=(set(FILES)-{'OPEN.json'})|{'PROVIDER.json'}:raise ValueError('Original partial-batch COMMIT inventory differs')
        for name,h in commit['files'].items():
            if PurePosixPath(name).name!=name or sha(terminal[prefix+name])!=h:raise ValueError('Original partial-batch COMMIT bytes differ')
        if json.loads(terminal[prefix+'PROVIDER.json'])!=e['result']['proof']:raise ValueError('Original result proof differs')
        out['PROVIDER.json']=terminal[prefix+'PROVIDER.json'];out['COMMIT.json']=terminal[prefix+'COMMIT.json']
    else:out['PROVIDER.json']=json.dumps(e['result']['proof'],sort_keys=True).encode()
    record=dict(status='PARTIAL_BATCH_RECOVERY',unit=unit,contract_sha256=digest(contract),outcome=row['outcome'],
        row=row,files={k:sha(v) for k,v in out.items()},original_commit_present=original_commit_present,recovery_sha256=sha(checked(base,e['recovery'])))
    out['PARTIAL_BATCH_RECOVERY.json']=json.dumps(record,sort_keys=True).encode()
    return out

def enable_partial_ledger():
    """New adapter view excludes recovered units from execution, keeps their spend."""
    from research.act_continuation_20261027.recovery351 import adapter
    cls=adapter.RecoveryLedger
    if getattr(cls,'_partial_batch_recovery_enabled',False):return
    original_init,original_state,original_open=cls.__init__,cls.state,cls.open
    original_inherited,original_summary=cls.inherited_rows,cls.summary
    def validate(self,unit):
        folder=self.folder/'episodes'/digest(unit);record=read(folder/'PARTIAL_BATCH_RECOVERY.json')
        if record['unit']!=unit or record['contract_sha256']!=self.identity or record['status']!='PARTIAL_BATCH_RECOVERY' or (folder/'COMMIT.json').exists()!=record.get('original_commit_present',False):raise ValueError('Partial recovery identity differs')
        for name,h in record['files'].items():
            if PurePosixPath(name).name!=name or sha((folder/name).read_bytes())!=h:raise ValueError('Partial recovery bytes differ')
        return record
    def init(self,*args,**kwargs):
        original_init(self,*args,**kwargs)
        self.partial_recoveries={u:validate(self,u) for u in self.units if (self.directory(u)/'PARTIAL_BATCH_RECOVERY.json').exists()}
        self.units={u:v for u,v in self.units.items() if u not in self.partial_recoveries}
    def state(self,unit):
        if unit in getattr(self,'partial_recoveries',{}):return validate(self,unit)['outcome']
        return original_state(self,unit)
    def opened(self,unit):
        spent=dict(controls=0,physics_steps=0,neural_queries=0)
        for key in list(self.units)+list(self.partial_recoveries):
            if self.state(key) in ('SUCCESS','FAILURE','INVALID_INITIAL'):
                record=validate(self,key) if key in self.partial_recoveries else read(self.directory(key)/'COMMIT.json')
                for name,counter in (('controls','control_entered'),('physics_steps','physics_reserved'),('neural_queries','query_entered')):spent[name]+=record['row']['counters'].get(counter,0)
        if any(spent[k]+n>self.scope['budget'][k] for k,n in (('controls',1000),('physics_steps',50000),('neural_queries',167))):raise ValueError('Partial recovery spend exceeds remaining original budget')
        return original_open(self,unit)
    def inherited(self):
        return original_inherited(self)+[dict(unit=u,kind='PARTIAL_BATCH_RECOVERY',outcome=r['outcome'],original_commit_recovered=r.get('original_commit_present',False)) for u,r in self.partial_recoveries.items()]
    def summary(self):
        value=original_summary(self);value['partial_batch_recoveries']=list(self.partial_recoveries);return value
    cls.__init__,cls.state,cls.open,cls.inherited_rows,cls.summary=init,state,opened,inherited,summary
    cls._partial_batch_recovery_enabled=True
