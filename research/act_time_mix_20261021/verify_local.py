"""Final archive -> new root -> actual production reader, without torch/model loading."""
import json
from pathlib import Path
import subprocess
import sys
import tarfile
import shutil
import numpy as np
from .package import build,ROOT
from research.pusht_act_pool_20261021.portable_unit.manifest import atomic,sha


def main(revision='r2'):
    local=ROOT/'reports/act_time_mix_20261021/local'
    receipt=build(local/('package_final_'+revision))
    clean=local/('relocated_final_'+revision);clean.mkdir()
    with tarfile.open(receipt['path']) as tf:
        for member in tf.getmembers():
            name=Path(member.name)
            if name.is_absolute() or '..' in name.parts or not member.isfile():raise ValueError('Unsafe package member')
            target=clean/name;target.parent.mkdir(parents=True,exist_ok=True)
            with tf.extractfile(member) as src,target.open('xb') as dest:shutil.copyfileobj(src,dest)
    command=[sys.executable,'-B','-m','research.act_time_mix_20261021.driver','preflight','--root',str(clean)]
    p=subprocess.run(command,cwd=clean,text=True,capture_output=True,check=True,timeout=40)
    proof=json.loads(p.stdout)
    if proof['bc_valid_per_sample']!=[16,16,2,1] or proof['pair_valid_per_sample']!=[15,15,2,1]:
        raise ValueError('Real final anchors time mask differs')
    # Real production sampler cut/reload; observations reconstructed by the same reader.
    code='''
import json
from pathlib import Path
from research.act_time_mix_20261021.driver import inputs,paired_numpy,batch_hash
c,ds,s,p=inputs(Path.cwd())
for _ in range(2):s.draw()
saved=s.state();x,y=paired_numpy(ds,s.draw());expected=(batch_hash(x),batch_hash(y),s.state())
_,ds2,r,_=inputs(Path.cwd());r.restore(saved)
u,v=paired_numpy(ds2,r.draw());assert expected==(batch_hash(u),batch_hash(v),r.state())
print(json.dumps(dict(next_pair_equal=True,cursor=3,model_loads=0,optimizer_updates=0)))
'''
    q=subprocess.run([sys.executable,'-B','-c',code],cwd=clean,text=True,capture_output=True,check=True,timeout=40)
    cfg=clean/'model_assets/config.json';hidden=cfg.with_suffix('.missing_test');cfg.rename(hidden)
    try:missing=subprocess.run(command,cwd=clean,text=True,capture_output=True,timeout=40)
    finally:hidden.rename(cfg)
    if missing.returncode==0 or 'config.json' not in missing.stderr:raise ValueError('Missing real config not rejected')
    # Hand-calculated independent array algebra, including zero and last two anchors.
    n=5;t=np.array([1,3,4]);lanes=np.arange(16);mask=t[:,None]+lanes<n
    targets=np.stack([t[:,None]+lanes]*2,-1).astype(float)
    current=np.zeros_like(targets);past=np.zeros_like(targets)
    for b,start in enumerate(t):
        current[b,:,0]=start+lanes
        past[b,:,0]=start-1+lanes
    assert np.array_equal(current[:,:15,0],past[:,1:,0])
    def mean(error,m):return np.mean(np.where(m[:,:,None],np.abs(error),0).sum((1,2))/(m.sum(1)*2))
    a=np.zeros_like(current);bc=mean(current-a,mask)
    pair=2*mean(.5*current[:,:15]+.5*past[:,1:]-a[:,:15],mask[:,:15])
    assert np.isclose(pair,2*bc)
    changed=current.copy();changed[~mask]=1e20
    assert mean(changed-a,mask)==bc
    result=dict(status='CLEAN_ARCHIVE_REAL_READER_PREFLIGHT_PASS_MODEL_NOT_RUN',bundle=receipt,
        real_inputs=proof,sampler_replay=json.loads(q.stdout),missing_config_rejected=True,
        independent_time_and_mask_math=True,actual_model_loads=0,actual_optimizer_updates=0,
        real_native_gradient_and_full_checkpoint='NOT_RUN_REQUIRES_CLOUD',native_rollouts=0,formal_updates=0)
    atomic(ROOT/('reports/act_time_mix_20261021/LOCAL_VERIFICATION_'+revision+'.json'),result)
    print(json.dumps(result))


if __name__=='__main__':main(sys.argv[1] if len(sys.argv)>1 else 'r2')
