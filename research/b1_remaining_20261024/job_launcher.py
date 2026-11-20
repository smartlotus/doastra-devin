"""Own the complete cloud process group before announcing B1 closure."""
from pathlib import Path
import argparse
import os
import subprocess
import sys
import time
from .training_sequence import identity
from research.pusht_formal_act_20261024.portable_unit.manifest import read,sha,atomic


def group_members(group,proc=Path('/proc')):
    """Read kernel group identity, including grandchildren after parent exit."""
    result=[]
    for folder in proc.iterdir():
        if not folder.name.isdigit():continue
        try:
            fields=(folder/'stat').read_text().rsplit(')',1)[1].split()
            if int(fields[2])==group and fields[0] not in ('Z','X'):
                result.append(dict(pid=int(folder.name),start_ticks=int(fields[19]),state=fields[0]))
        except FileNotFoundError:continue  # Process exited during kernel snapshot.
    return sorted(result,key=lambda v:v['pid'])


def main(base,job_sha256):
    base=Path(base).resolve();job=base/'JOB_CONFIG.json'
    if sys.platform!='linux':raise ValueError('Cloud Linux process group required')
    if sha(job)!=job_sha256:raise ValueError('Exact host-bound job required')
    config=read(job);source=base/'source';index=read(base/'SOURCE_INDEX.json')
    os.environ['B1_EXCHANGE_BASE']=str(base)
    if sha(base/'SOURCE_INDEX.json')!=config['source_index_sha256']:raise ValueError('Bound source index differs')
    relative='research/b1_formal30_20261024/job_launcher.py'
    if Path(__file__).resolve()!=source/relative or sha(__file__)!=index['sources'][relative]['sha256']:
        raise ValueError('Exact staged launcher required')
    context={k:config[k] for k in ('task_id','owner_thread','endpoint','notebook_uuid','source_packet_sha256')}
    if context['task_id']!='B1-NEXT-PAIRED120-20261024':raise ValueError('Wrong cloud task')
    with (base/'LAUNCHER.claim').open('x') as f:f.write(str(os.getpid()))
    env=dict(os.environ,PYTHONPATH=str(source),PYTHONDONTWRITEBYTECODE='1')
    argv=[sys.executable,'-B','-m','research.b1_formal30_20261024.cloud_entry','--base',str(base),'--job-sha256',job_sha256]
    atomic(base/'JOB_INTENT.json',dict(context,argv=argv))
    with (base/'job_stdout.log').open('xb') as log:
        child=subprocess.Popen(argv,cwd=source,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        owner=identity(child.pid)
        if os.getpgid(child.pid)!=child.pid:raise ValueError('Dedicated child session required')
        atomic(base/'JOB_STARTED.json',dict(owner,process_group=child.pid))
        code=child.wait();log.flush();os.fsync(log.fileno())
    while True:
        members=group_members(child.pid)
        if not members:break
        # STOP belongs only to this run; do not kill or release a live group.
        (base/'STOP').touch(exist_ok=True)
        atomic(base/'CHILD_TREE_PENDING.json',dict(context,process_group=child.pid,members=members,
               release_eligible=False,epoch=time.time()),replace=True)
        time.sleep(5)
    atomic(base/'JOB_EXIT.json',dict(child=owner,exit_code=code,stdout_closed=True))
    closed=dict(context,process_group=child.pid,original_child=owner,members=[],
                status='EXACT_CHILD_PROCESS_GROUP_EMPTY',epoch=time.time())
    atomic(base/'CHILD_TREE_CLOSED.json',closed)
    training=read(base/'TRAINING_RESULT.json') if (base/'TRAINING_RESULT.json').exists() else None
    delivery=None;delivery_error=None
    if code==0 and training is not None:
        try:
            from research.b1_remaining_20261024.training_delivery import save
            delivery=save(base,config,context)
        except Exception as error:delivery_error=type(error).__name__
    complete=delivery is not None and delivery.get('status')=='NEXT_MODEL_OUTPUTS_PROVIDER_VERIFIED'
    final=dict(context,status='B1_NEXT_MODEL_PROVIDER_SAVED_GROUP_CLOSED' if complete else 'B1_CLOSED_INCOMPLETE_EVIDENCE',
        child_exit=read(base/'JOB_EXIT.json'),child_tree=closed,training_delivery=delivery,
        actual_formal_updates=training['formal_optimizer_updates'] if training else 'UNKNOWN_NO_FINAL_RECEIPT',
        qualification_updates=training['qualification_optimizer_updates'] if training else 'UNKNOWN_NO_FINAL_RECEIPT',
        development_episodes=0,delivery_error_type=delivery_error,
        release_eligible=False,release_requires='Host independent provider full readback and current exact group check')
    if not complete:
        try:
            from .failure_archive import save
            final['failure_delivery']=save(base,config,context)
        except Exception as error:final['failure_save_error_type']=type(error).__name__
    atomic(base/'FINAL.json',final)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--base',required=True);parser.add_argument('--job-sha256',required=True)
    args=parser.parse_args();main(args.base,args.job_sha256)
