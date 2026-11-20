"""Source bootstrap -> original Drive inputs/environment -> exact late-bound entry."""
import argparse,os,sys,time,signal
from pathlib import Path
def run(base):
 from research.b1_formal30_20261024.runtime import connect
 from research.b1_formal30_20261024.cold_start import command
 from research.b1_formal30_20261024.native_environment import restore
 from research.pusht_dataset192_cloud_20261022.common import unpack,sha
 from research.pusht_formal_act_20261024.portable_unit.manifest import read,atomic,inside
 base=Path(base).resolve();config=read(base/'JOB_CONFIG.json');source=base/'source'
 def exhausted(signum,frame):raise TimeoutError('Original setup1800 exhausted')
 remaining=1800-(time.time()-config['provider_started_epoch'])
 if remaining<=0:raise TimeoutError('Original setup1800 exhausted')
 signal.signal(signal.SIGALRM,exhausted);signal.setitimer(signal.ITIMER_REAL,remaining)
 os.environ['B1_EXCHANGE_BASE']=str(base)
 if sys.platform!='linux' or sys.version_info[:2]!=(3,13):raise ValueError('Original Linuxcp313 required')
 _,boundary=connect(source,config['provider_binding']);objects=boundary.controlled.objects
 def checkpoint():
  if (base/'STOP').exists():raise RuntimeError('STOP before cold operation')
  if time.time()-config['provider_started_epoch']>=1800:raise TimeoutError('Original setup1800 exhausted')
  boundary.ensure()
 for name,ref,cap in [('packet',config['packet_provider'],4*1024**3),
                      ('environment',read(source/'environment/TRAINING_ENVIRONMENT_INPUT.json')['provider_ref'],16*1024**3)]:
  checkpoint();archive=base/(name+'.tar');proof=objects.get(ref,archive,ref['bytes'])
  if archive.stat().st_size!=ref['bytes'] or sha(archive)!=ref['sha256']:raise ValueError('Original provider input differs')
  atomic(base/(name.upper()+'_RESTORE.json'),proof);checkpoint();unpack(archive,base/name,cap)
 env=base/'environment'
 for row in read(env/'manifest.json')['assets']:
  p=inside(env,row['relative_path'])
  if p.stat().st_size!=row['size_bytes'] or sha(p)!=row['sha256']:raise ValueError('Original wheel member differs')
 checkpoint();python=base/'venv/bin/python'
 command(base,'CREATE_VENV',[sys.executable,'-m','venv','--copies','--without-pip',base/'venv'],boundary)
 checkpoint();command(base,'INSTALL_FIXED_WHEELS',[sys.executable,'-m','pip','--python',python,'install','--no-index',
  '--require-hashes','--find-links',env/'wheels','-r',env/'linux_requirements.lock'],boundary)
 checkpoint();command(base,'PIP_CHECK',[sys.executable,'-m','pip','--python',python,'check'],boundary)
 checkpoint();restore(base,objects,boundary,read(source/'environment/NATIVE_ENVIRONMENT_INPUT.json'))
 checkpoint()
 runtime=dict(config['runtime_limits'],python=str(python),boot_id=Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
  endpoint=config['endpoint'],provider_kind='colab',exchange_base=str(base),
  provider_started_epoch=config['provider_started_epoch'],provider_lease_deadline_epoch=config['provider_lease_deadline_epoch'])
 atomic(base/'RUNTIME.json',runtime)
 argv=[str(python),'-B',str(base/'packet/entry.py'),'--packet',str(base/'packet'),
  '--index-sha256',config['packet_index_sha256'],'--runtime',str(base/'RUNTIME.json'),'--work',str(base/'evaluation')]
 atomic(base/'EVALUATION_EXEC_INTENT.json',dict(argv=argv,optimizer_updates=0))
 signal.setitimer(signal.ITIMER_REAL,0)
 os.execve(str(python),argv,dict(os.environ,PYTHONDONTWRITEBYTECODE='1',PYTHONPATH=str(base/'packet/deployment')))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--base',required=True);run(p.parse_args().base)
