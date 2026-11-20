"""Local terminal/archive counterexamples; synthetic scientific rows only."""
import copy
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
import time
import hashlib
import numpy as np
from research.pusht_act_pool_20261021.portable_unit.manifest import read,sha
from .archive_acceptance import EvidenceSink,accept
from .evaluation import units,open_unit,record,analyze
from .legal import METRIC
from .prefix import PREFIX_CAPS,MODEL_CAPS
from .cloud_entry import close_child
from .verify import reject
from .data_transport import SCHEMA,PINS


def main():
    c=read('plans/act_time_mix_20261021/FORMAL_V1.json')
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp);run=root/'run';evaluation=run/'evaluation';evaluation.mkdir(parents=True)
        def save(name,value):
            p=run/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(value))
        for unit in units(c):
            open_unit(evaluation,unit);p=evaluation/(unit['id']+'.npz')
            success=unit['arm']=='C1' and unit['root']==c['development_roots'][0]
            np.savez(p,physical_candidates=np.zeros((1,6,2),np.float32),legal_mask=np.ones((1,6),bool),action_xy=np.zeros((1,2),np.float32),
                     dxy=np.asarray([.1,0. if success else .1]),yaw_error_deg=np.zeros(2))
            row=dict(unit=unit,status='VALID',success=success,initial_state_sha256=str(unit['root'])+unit['condition'],
                     candidate_metric=dict(metric=METRIC,L=6,T=6,executed_vectors=1,unexecuted_candidates=5),trajectory_path=p.name,trajectory_sha256=sha(p))
            record(evaluation,unit,row)
        summary=analyze(c,evaluation);save('evaluation/FINAL.json',summary)
        save('prefix/RESULT.json',dict(status='MX_SAME_RUNTIME_PREFIX_PASS',native_charged=PREFIX_CAPS,model_calls=MODEL_CAPS))
        totals=dict(current_forward=500,anchor_forward=500,backward=500,optimizer_returned=500,zero_latent_verified=1000)
        for arm in c['arms']:
            save(f'training/{arm}/FINAL.json',dict(theta0='fixture',step=250))
            for step in range(1,251):save(f'training/{arm}/STEP_{step:04}.json',dict(inputs=dict(fixture_index=step)))
            events=run/f'training/{arm}/CALLS_0.jsonl'
            events.write_text(''.join(json.dumps(dict(event=k))+'\n' for k,n in totals.items() for _ in range(n//2)))
        job=dict(result=summary,release='ORIGINAL_HOST_REQUIRED',independent_post_release_readback='REQUIRED',endpoint='fixture')
        save('RESULT.json',job);outer=dict(result=dict(job,actual_optimizer_updates=500,actual_call_counts=totals,truncated_call_tail=False))
        descriptor=dict(transport_schema=SCHEMA,artifact=dict(format='tar',bytes=10240,sha256='d'*64),parts=[dict(index=1,offset=0,bytes=10240,sha256='d'*64,file_id='fixture-data-part',tier='PROVIDER_API_FULL_BYTE_SHA256_READBACK')])
        raw_descriptor=json.dumps(descriptor).encode();data_provider=dict(descriptor,descriptor=dict(file_id='fixture-data-descriptor',bytes=len(raw_descriptor),sha256=hashlib.sha256(raw_descriptor).hexdigest(),tier='PROVIDER_API_FULL_BYTE_SHA256_READBACK'))
        transport_dir=root/'input_transport';transport_dir.mkdir();(transport_dir/'provider_descriptor.json').write_bytes(raw_descriptor)
        from . import data_transport
        restore_proof=dict(data_provider,status='MX_ORDERED_TAR_PROVIDER_DESCRIPTOR_AND_ARCHIVE_VERIFIED',descriptor_full_provider_bytes_sha256=True,
            upstream_source_sha256=PINS,adapter_sha256=sha(Path(data_transport.__file__)),archive_readback=dict(status='INDEPENDENT_ALL_PARTS_AND_ARCHIVE_FULL_SHA256_PASS',bytes=10240,sha256='d'*64,parts=1))
        (transport_dir/'RESTORE_RECEIPT.json').write_text(json.dumps(restore_proof))
        # A large weight member is streamed past, not retained in the evidence sink.
        weights=run/'training/C0/step0250.pt';weights.write_bytes(b'fixture-weight'*300000)
        wire=io.BytesIO()
        with tarfile.open(fileobj=wire,mode='w') as tf:
            for p in sorted(root.rglob('*')):
                if p.is_file():tf.add(p,arcname=p.relative_to(root).as_posix())
        sink=EvidenceSink(16*1024**2);raw=wire.getvalue()
        for start in range(0,len(raw),7919):sink.write(raw[start:start+7919])
        files=sink.finish()
        def check(items,value=outer):return accept(items,c,value,expected_data_provider=data_provider)
        actual=check(files)
        assert actual['actual_optimizer_updates']==500 and actual['actual_evaluation_episodes']==24
        assert not any(x.endswith('.pt') for x in files)
        wrong=copy.deepcopy(outer);wrong['result']['actual_call_counts']['optimizer_returned']=499;reject(lambda:check(files,wrong))
        missing=dict(files);missing.pop('run/evaluation/'+units(c)[-1]['id']+'.RESULT.json');reject(lambda:check(missing))
        wrong=copy.deepcopy(files);bad=json.loads(wrong['run/evaluation/FINAL.json']);bad['successes']['C1']+=1;wrong['run/evaluation/FINAL.json']=json.dumps(bad).encode();reject(lambda:check(wrong))
        wrong=dict(files);wrong['input_transport/provider_descriptor.json']=b'{}';reject(lambda:check(wrong))
        if os.name=='nt':
            from scripts.colab_cli_20261020.m2_v4.owner_identity import identity
            stop=root/'STOP';code='import sys,time\nfrom pathlib import Path\np=Path(sys.argv[1])\nwhile not p.exists():time.sleep(.02)\n'
            with (root/'child.log').open('wb') as out:
                child=subprocess.Popen([sys.executable,'-c',code,str(stop)],stdout=out,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW)
                owner=identity(child.pid)
                try:
                    try:close_child(child,dict(owner,pid=-1),stop,1,identity)
                    except RuntimeError:pass
                    else:raise AssertionError('Foreign child identity was accepted')
                    assert child.poll() is None and not stop.exists()
                    assert close_child(child,owner,stop,2,identity)==0
                finally:
                    if child.poll() is None:close_child(child,owner,stop,1,identity)
        print(json.dumps(dict(status='LOCAL_HOST_TERMINAL_ARCHIVE_CHECKS_PASS',synthetic_updates=500,synthetic_episodes=24,
                              actual_formal_updates=0,actual_native_episodes=0,real_VM=0,
                              streamed_archive_bytes=len(raw),retained_evidence_bytes=sink.total,
                              rejects=['journal count mismatch','missing actual evaluation unit','summary mismatch','input descriptor mismatch','foreign retained child identity'],
                              retained_child_safe_stop='ACTUAL_LOCAL_PROCESS_PASS' if os.name=='nt' else 'NOT_RUN')))


if __name__=='__main__':main()
