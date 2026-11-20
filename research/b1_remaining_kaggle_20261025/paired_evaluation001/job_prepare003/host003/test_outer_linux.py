"""Real CPU process-tree/signal test; never model, simulator, or provider code."""
import argparse,hashlib,json,os,signal,subprocess,sys,time,tarfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[5];sys.path.insert(0,str(ROOT))
from research.b1_remaining_kaggle_20261025.paired_evaluation001.job_prepare003.host003.launcher import supervise_outer
from research.b1_remaining_kaggle_20261025.paired_evaluation001.native_matrix001 import process_tree
from research.b1_formal30_20261024.training_sequence import identity
from research.pusht_formal_act_20261024.portable_unit.provider_persistence import archive_files
def save(p,v):
 with Path(p).open('x') as f:json.dump(v,f,indent=2)
def child(base,kind):
 base=Path(base)
 if kind=='success':save(base/'CHILD.json',identity(os.getpid()));return
 signal.signal(signal.SIGTERM,signal.SIG_IGN)
 if kind=='grandchild':
  save(base/'GRANDCHILD.json',dict(identity(os.getpid()),session=os.getsid(0)))
 else:
  subprocess.Popen([sys.executable,'-B',__file__,'--mode','child','--kind','grandchild','--base',str(base)],start_new_session=True)
  save(base/'CHILD.json',dict(identity(os.getpid()),session=os.getsid(0)))
 while True:time.sleep(.02)
def supervisor(base,kind):
 base=Path(base)
 # The base exists but the original missing outer directory does not.
 assert not (base/'outer').exists()
 started=time.monotonic()
 result=supervise_outer([sys.executable,'-B',__file__,'--mode','child','--kind',kind,'--base',str(base)],
  base,10,cwd=ROOT,environment=dict(os.environ,PYTHONDONTWRITEBYTECODE='1'),grace_seconds=2,soft_stop_seconds=2)
 save(base/'SUPERVISOR_RETURN.json',dict(code=result,elapsed=time.monotonic()-started,descendants=process_tree.descendants()))
def driver(destination):
 destination=Path(destination);destination.mkdir(parents=True,exist_ok=False)
 unrelated=subprocess.Popen([sys.executable,'-B','-c','import time;time.sleep(60)'],start_new_session=True)
 unrelated_id=identity(unrelated.pid);results=[]
 try:
  for kind in ('success','first_sigterm','repeated_sigterm'):
   base=destination/kind;base.mkdir()
   retained=base/'evaluation/run/closeout/delivery/ARCHIVE_SENTINEL.bin';retained.parent.mkdir(parents=True)
   retained.write_bytes(b'CPU TEST existing archive path; never provider proof')
   before=hashlib.sha256(retained.read_bytes()).hexdigest()
   with (base/'HARNESS.log').open('xb') as log:
    helper=subprocess.Popen([sys.executable,'-B',__file__,'--mode','supervisor','--kind',kind,'--base',str(base)],stdout=log,stderr=subprocess.STDOUT)
    if kind!='success':
     deadline=time.monotonic()+5
     while not (base/'GRANDCHILD.json').exists() and helper.poll() is None and time.monotonic()<deadline:time.sleep(.02)
     assert (base/'GRANDCHILD.json').is_file(),'Actual setsid descendant must exist before signal'
     owner=identity(helper.pid);os.kill(helper.pid,signal.SIGTERM)
     if kind=='repeated_sigterm':
      time.sleep(.15);assert identity(helper.pid)==owner
      os.kill(helper.pid,signal.SIGTERM);time.sleep(.05);os.kill(helper.pid,signal.SIGTERM)
    assert helper.wait(timeout=12)==0
   returned=json.loads((base/'SUPERVISOR_RETURN.json').read_text())
   end=json.loads((base/'outer/supervised/EXIT.json').read_text())
   assert not returned['descendants'] and end['owned_descendants_empty'] and end['stdout_closed']
   assert returned['elapsed']<10.5
   if kind!='success':assert (base/'STOP').exists() and (base/'FORCE_STOP').exists() and returned['code']!=0
   for name in ('CHILD.json','GRANDCHILD.json'):
    if (base/name).exists():
     old=json.loads((base/name).read_text());current=process_tree.proc(old['pid'])
     assert current is None or current['start_ticks']!=old['start_ticks']
   assert unrelated.poll() is None and identity(unrelated.pid)==unrelated_id
   assert hashlib.sha256(retained.read_bytes()).hexdigest()==before
   files={p.relative_to(base).as_posix():p for p in base.rglob('*') if p.is_file()}
   archive=archive_files(destination/(kind+'.tar'),files)
   with tarfile.open(archive) as t:
    for member in t:
     with t.extractfile(member) as stream:assert stream.read()==files[member.name].read_bytes()
   results.append(dict(kind=kind,**returned,original_archive_sha256=before,unrelated_unchanged=True,all_archive_members_readback=True))
  save(destination/'RESULT.json',dict(status='REAL_LINUX_OUTER_SIGNAL_AND_TREE_PASS',cases=results,unrelated_identity=unrelated_id,provider_calls=0,model_calls=0))
 finally:
  if unrelated.poll() is None and identity(unrelated.pid)==unrelated_id:unrelated.terminate();unrelated.wait(timeout=3)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--mode',choices=['driver','supervisor','child'],required=True);p.add_argument('--base',required=True);p.add_argument('--kind');a=p.parse_args()
 if a.mode=='driver':driver(a.base)
 elif a.mode=='supervisor':supervisor(a.base,a.kind)
 else:child(a.base,a.kind)
