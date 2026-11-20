"""Two fixed official train episodes, audit-only raw inputs. No simulation."""
from pathlib import Path
import hashlib
import json
import os
import sys
import tarfile
import time

ROOT=Path(__file__).resolve().parents[3]
REPORT=ROOT/'reports/branch3_can_r2_20261020/c1_prepare_v1'
SPEC=REPORT/'INPUT_PREP_CONTRACT.json'


def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda:f.read(1024**2),b''):h.update(block)
    return h.hexdigest()


def main():
    start=time.monotonic();spec=json.loads(SPEC.read_text())
    if spec['status']!='FROZEN_TWO_TRAIN_INPUT_PREPARATION':raise RuntimeError('Frozen input-only scope required')
    if sha(Path(__file__))!=spec['source_sha256']:raise RuntimeError('Input exporter source drift')
    out=ROOT/spec['output'];out.mkdir()
    started=dict(pid=os.getpid(),epoch=time.time(),scope='RAW_TWO_TRAIN_AUDIT_INPUTS_ONLY_NO_MUJOCO',contract_sha256=sha(SPEC))
    (REPORT/'INPUT_PREP_STARTED.json').open('x').write(json.dumps(started,indent=2)+'\n')
    raw=ROOT/spec['raw_path']
    if raw.stat().st_size!=spec['raw_bytes'] or sha(raw)!=spec['raw_sha256']:raise RuntimeError('Original PH bytes differ')
    import numpy as np
    import h5py
    if not Path(h5py.__file__).resolve().is_relative_to(ROOT/'.runtime/branch3_can_offline_candidate_20261020_v3/venv'):
        raise RuntimeError('Read-only HDF5 reader environment differs')
    rows=[]
    with h5py.File(raw,'r') as f:
        train=[x.decode() if isinstance(x,bytes) else str(x) for x in f['mask/train'][()]]
        valid=[x.decode() if isinstance(x,bytes) else str(x) for x in f['mask/valid'][()]]
        assert len(train)==180 and len(valid)==20 and not set(train)&set(valid)
        assert sorted(train,key=lambda x:int(x.split('_')[1]))[:2]==spec['episode_ids']
        env=f['data'].attrs['env_args'];env=env.decode() if isinstance(env,bytes) else str(env)
        (out/'env_args.json').open('w',encoding='utf8').write(env)
        for name,n in zip(spec['episode_ids'],[118,113]):
            data=f['data'][name];states=data['states'][()];actions=data['actions'][()]
            assert states.shape==(n,71) and actions.shape==(n,7)
            assert states.dtype==np.float64 and actions.dtype==np.float64
            assert np.isfinite(states).all() and np.isfinite(actions).all()
            assert np.abs(actions).max()<=1+1e-12
            prefix=out/name;prefix.mkdir()
            np.save(prefix/'raw_state_audit_only.npy',states,allow_pickle=False)
            np.save(prefix/'raw_action.npy',actions,allow_pickle=False)
            xml=data.attrs['model_file'];xml=xml.decode() if isinstance(xml,bytes) else str(xml)
            (prefix/'MODEL_ORIGINAL.xml').open('w',encoding='utf8',newline='').write(xml)
            rows.append(dict(id=name,partition='official_train',role='ENGINEERING_EXPOSED_RAW_AUDIT_INPUT_NOT_POLICY_FEATURE',
                        source_episode_id=name,raw_source_sha256=spec['raw_sha256'],original_states=n,original_actions=n,
                        original_adjacent_transitions=n-1,terminal_observation_added=False,state_dim=71,action_dim=7,
                        action_min=actions.min(axis=0).tolist(),action_max=actions.max(axis=0).tolist()))
    files={p.relative_to(out).as_posix():dict(bytes=p.stat().st_size,sha256=sha(p)) for p in out.rglob('*') if p.is_file()}
    result=dict(status='TWO_RAW_TRAIN_INPUTS_BYTE_LOCKED_VISUAL_UNQUALIFIED',source=spec,
                episodes=rows,files=files,reader=dict(python=sys.version,h5py=h5py.__version__,numpy=np.__version__),
                elapsed_seconds=time.monotonic()-start,mujoco_imports=int('mujoco' in sys.modules),
                physics=0,renders=0,optimizer_updates=0,qualified_visual_episodes=0,normalization_fitted=False)
    assert result['mujoco_imports']==0 and result['elapsed_seconds']<spec['wall_seconds']
    assert sum(v['bytes'] for v in files.values())<spec['output_bytes']
    manifest=REPORT/'INPUT_MANIFEST.json';manifest.open('x',encoding='utf8').write(json.dumps(result,indent=2)+'\n')
    (out/'INPUT_MANIFEST.json').open('xb').write(manifest.read_bytes())
    archive=ROOT/spec['archive']
    with tarfile.open(archive,'x:gz') as tar:
        for p in sorted(out.rglob('*')):
            if p.is_file():tar.add(p,arcname=p.relative_to(out).as_posix(),recursive=False)
    receipt=dict(status=result['status'],archive=spec['archive'],archive_bytes=archive.stat().st_size,
                 archive_sha256=sha(archive),manifest_sha256=sha(manifest),episodes=2,states=231,actions=231,
                 original_adjacent_transitions=229,visual_qualified=0,elapsed_seconds=time.monotonic()-start)
    (REPORT/'INPUT_EXPORT_RECEIPT.json').open('x',encoding='utf8').write(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps(receipt))


if __name__=='__main__':main()
