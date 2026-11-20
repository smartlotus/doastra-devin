"""Local saved-evidence audit; no simulation, network or model allocation."""
from pathlib import Path
import hashlib,json
import numpy as np
from binding import ROOT,read,sha

def safe(root,name):
    p=(Path(root)/name).resolve();p.relative_to(Path(root).resolve());return p

def parent_reference(packet):
    ref=packet['external_model_reference'];folder=ROOT/Path(packet['candidate']['path']).parent
    recovery_path=folder/'QUALIFIED_C2_RECOVERY.json';audit_path=folder/'QUALIFIED_C2_AUDIT.json'
    if sha(recovery_path)!=ref['parent_recovery_sha256'] or sha(audit_path)!=ref['parent_audit_sha256']:raise ValueError('Frozen parent proof drift')
    recovery=read(recovery_path);audit=read(audit_path);baseline=read(folder/'QUALIFIED_C2_BASELINE.json')
    if any(recovery[k]!=ref[r] for k,r in [('file_id','archive_file_id'),('bytes','archive_bytes'),('sha256','archive_sha256')]):raise ValueError('Parent archive identity differs')
    if audit['full_archive_sha256']!=ref['archive_sha256'] or audit['full_archive_bytes']!=ref['archive_bytes']:raise ValueError('Parent audit archive differs')
    evidence=Path(recovery['evidence_dir']).resolve();evidence.relative_to(ROOT)
    member=read(evidence/'EVIDENCE_MANIFEST.json')[ref['member']]
    if member!={'bytes':ref['bytes'],'sha256':ref['sha256']}:raise ValueError('Retained parent member manifest differs')
    if baseline['fingerprint']['model']!={'type':'bytes','bytes':ref['bytes'],'sha256':ref['sha256']}:raise ValueError('Parent typed model fingerprint differs')
    return ref

def audit_payload(record,run,ref):
    external=0
    for item in record['payloads']:
        if 'external_reference' in item:
            if ('file' in item or item['path']!='/model' or item['type']!='bytes'
                    or item['external_reference']!=ref or item['bytes']!=ref['bytes'] or item['raw_sha256']!=ref['sha256']):
                raise ValueError('Only exact frozen external/model reference is permitted')
            if record['fingerprint']['model']!={'type':'bytes','bytes':ref['bytes'],'sha256':ref['sha256']}:raise ValueError('External reference not bound to actual typed fingerprint')
            external+=1;continue
        if 'file' not in item:raise ValueError('Unregistered missing local payload')
        p=safe(run,item['file'])
        if item['type']=='numpy':
            array=np.load(p,allow_pickle=False)
            if array.dtype.str!=item['dtype'] or list(array.shape)!=item['shape']:raise ValueError('Numeric payload shape/dtype differs')
            raw=np.ascontiguousarray(array).tobytes()
        elif item['type']=='bytes':raw=p.read_bytes()
        else:raise ValueError('Unknown local payload type')
        if len(raw)!=item['bytes'] or hashlib.sha256(raw).hexdigest()!=item['raw_sha256']:raise ValueError('Local payload raw hash differs')
    return external

def audit_visual_and_payloads(destination,packet,contract):
    run=Path(destination)/'run';ref=parent_reference(packet)
    external=sum(audit_payload(read(p),run,ref) for p in (run/'components').rglob('FINGERPRINT_AND_PAYLOADS.json'))
    if external<16:raise ValueError('Successful canonical model references incomplete')
    def load_frame(item,rgb=True):
        p=safe(run,item['path'])
        if sha(p)!=item['sha256']:raise ValueError('Frame file SHA differs')
        array=np.load(p,allow_pickle=False)
        if not np.isfinite(array).all():raise ValueError('Nonfinite image array')
        if rgb:
            if array.shape!=(84,84,3) or array.dtype!=np.uint8 or np.ptp(array)==0:raise ValueError('RGB schema/content differs')
            if hashlib.sha256(array.tobytes()).hexdigest()!=item['pixel_sha256']:raise ValueError('Raw RGB hash differs')
        elif array.shape!=(84,84,2) or array.dtype.kind not in ('i','u'):raise ValueError('Segmentation must retain integer label schema')
        return array
    rows=[json.loads(x) for x in (run/'MEASUREMENTS.jsonl').read_text().splitlines()]
    rgb=[r for r in rows if r.get('kind')=='state_rgb'];controls=[r for r in rows if r.get('kind')=='calibration']
    if [(r['episode'],r['index']) for r in rgb]!=[(e,i) for e,indices in contract['rgb_indices'].items() for i in indices]:raise ValueError('Exact six recorded-state image cases required')
    directions=[]
    for row in rgb:
        if set(row['images'])!=set(contract['cameras']) or set(row['repeat'])!=set(contract['cameras']):raise ValueError('Dual camera evidence absent')
        for camera in contract['cameras']:
            if not np.array_equal(load_frame(row['images'][camera]),load_frame(row['repeat'][camera])):raise ValueError('Same-context repeat differs')
        directions+=row.get('camera_direction',[])
    from extensions.can_r2.camera_direction import compare_landmarks
    if [r['camera'] for r in directions]!=contract['cameras']:raise ValueError('Both camera direction proofs required')
    for item in directions:
        load_frame(item['rgb']);load_frame(item['labels'],False)
        if item.get('scene_changed') is not False or item['pairs']!=compare_landmarks(item['landmarks'],contract['orientation_minimum_separation_pixels']):raise ValueError('Direction evidence differs')
    if [r['condition'] for r in controls]!=[c['id'] for c in contract['conditions']]:raise ValueError('Exact14 ordered controls required')
    for row,condition in zip(controls,contract['conditions']):
        if row['action']!=condition['action'] or row['start_signature']!=contract['qualified_c2_bound_signature']:raise ValueError('Control input/canonical identity differs')
        for side in ('before','after'):
            if set(row[side])!=set(contract['cameras']):raise ValueError('Control dual camera evidence absent')
            for item in row[side].values():load_frame(item)
    formats=[json.loads(x) for x in (run/'IMAGE_FORMAT_AUDIT.jsonl').read_text().splitlines()]
    segments=[v for v in formats if v.get('kind')=='segmentation'];colors=[v for v in formats if v.get('kind')!='segmentation']
    if len(segments)!=2 or len(colors)!=84:raise ValueError('Expected84RGB+2segmentation render records')
    for row in formats:
        is_segment=row.get('kind')=='segmentation'
        if row['shape']!=([84,84,2] if is_segment else [84,84,3]) or row['finite'] is not True:raise ValueError('Image format audit differs')
        p=run/'frames'/('orientation_'+row['camera']+'_labels.npy' if is_segment else row['stem']+'_'+row['camera']+'.npy')
        array=np.load(p,allow_pickle=False)
        if str(array.dtype)!=row['dtype'] or list(array.shape)!=row['shape']:raise ValueError('Saved frame and format audit disagree')
    return dict(state_rgb_cases=len(rgb),controls=len(controls),RGB_records=len(colors),segmentation_records=len(segments),
                external_model_rows=external,parent_dependency=ref,qualified_training_episodes=0)
