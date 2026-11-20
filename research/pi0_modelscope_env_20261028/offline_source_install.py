"""Install pinned source projects offline into an existing isolated Linux venv.

Run after the binary dependencies (including evdev and build tools) are present.
An installation receipt does not qualify HIP or authorize formal training.
"""
import argparse,json,os,shlex,shutil,signal,subprocess,sys
from pathlib import Path
try:
 from .environment import COMMITS,VERSIONS
except ImportError:
 from environment import COMMITS,VERSIONS


def launcher_text(python, adapter):
 return '#!/bin/sh\nexec '+shlex.quote(str(python))+' -B '+shlex.quote(str(adapter))+' "$@"\n'


def validate_probe(probe):
 if probe['platform']!='linux' or probe['python'][:2]!=[3,12]:
  raise ValueError('Linux CPython3.12 required')
 if probe['prefix']==probe['base_prefix']:
  raise ValueError('Isolated venv required')
 values=dict(line.split('=',1) for line in probe['config'].splitlines() if '=' in line)
 if {k.strip():v.strip().lower() for k,v in values.items()}.get('include-system-site-packages')!='false':
  raise ValueError('System site packages must be excluded')


def validate_installed(rows):
 for name,commit in COMMITS.items():
  row=rows[name]; direct=row['direct_url']
  if row['version']!=VERSIONS[name] or direct.get('url')!=f'https://github.com/huggingface/{name}.git':
   raise ValueError('Source/version mismatch: '+name)
  vcs=direct.get('vcs_info',{})
  if vcs.get('vcs')!='git' or vcs.get('commit_id')!=commit or vcs.get('requested_revision')!=commit:
   raise ValueError('Fixed Git provenance mismatch: '+name)


def install(python, repositories, run, *, create_sessions=True):
 if sys.platform!='linux':raise RuntimeError('Linux execution only')
 python=Path(python).absolute(); repositories=Path(repositories).resolve();run=Path(run).absolute()
 if run.exists():raise FileExistsError('Fresh attempt path required; preserve failed attempts')
 if shutil.disk_usage(run.parent).free<3*1024**3+512*1024**2:raise OSError('3GiB reserve plus source-build margin required')
 probe_code="import sys,json,pathlib;print(json.dumps(dict(platform=sys.platform,python=list(sys.version_info[:3]),prefix=sys.prefix,base_prefix=sys.base_prefix,config=(pathlib.Path(sys.prefix)/'pyvenv.cfg').read_text())))"
 validate_probe(json.loads(subprocess.check_output([str(python),'-B','-c',probe_code],text=True,timeout=20)))
 git=shutil.which('git')
 if not git:raise FileNotFoundError('git')
 sources={f'https://github.com/huggingface/{n}.git':dict(repository=str(repositories/(n+'.git')),commit=c) for n,c in COMMITS.items()}
 for source in sources.values():
  actual=subprocess.check_output([git,'-C',source['repository'],'rev-parse','HEAD'],text=True,timeout=15).strip()
  if actual!=source['commit']:raise ValueError('Repository differs')
 run.mkdir(); shim=run/'shim';shim.mkdir();(run/'tmp').mkdir()
 (run/'git.json').write_text(json.dumps(dict(git=git,sources=sources)))
 adapter=Path(__file__).with_name('offline_git.py').resolve()
 (shim/'git').write_text(launcher_text(python,adapter));(shim/'git').chmod(0o700)
 env={k:v for k,v in os.environ.items() if not k.startswith(('PIP_','GIT_CONFIG'))}
 env.update(PATH=str(shim)+os.pathsep+env.get('PATH',''),PI0_OFFLINE_GIT_CONFIG=str(run/'git.json'),GIT_ALLOW_PROTOCOL='file',GIT_LFS_SKIP_SMUDGE='1',PIP_CONFIG_FILE=os.devnull,PIP_NO_INPUT='1',PIP_DISABLE_PIP_VERSION_CHECK='1',TMPDIR=str(run/'tmp'),PYTHONDONTWRITEBYTECODE='1')
 def execute(argv,log,timeout):
  with (run/log).open('x') as stream:
   process=subprocess.Popen(list(map(str,argv)),env=env,stdout=stream,stderr=subprocess.STDOUT,start_new_session=create_sessions)
   try:code=process.wait(timeout=timeout)
   except subprocess.TimeoutExpired:
    try:
     if create_sessions:os.killpg(process.pid,signal.SIGKILL)
     else:process.kill()
    except ProcessLookupError:pass
    process.wait(timeout=15);raise
   if code:raise subprocess.CalledProcessError(code,argv)
 args=[python,'-B','-m','pip','--isolated','install','--no-index','--no-deps','--no-build-isolation','--no-cache-dir','--no-compile']+[f'{n} @ git+https://github.com/huggingface/{n}.git@{c}' for n,c in COMMITS.items()]
 execute(args,'source-install.log',180)
 code="import importlib.metadata as m,json; print(json.dumps({n:dict(version=m.version(n),direct_url=json.loads(m.distribution(n).read_text('direct_url.json') or '{}')) for n in ['lerobot','transformers']}))"
 rows=json.loads(subprocess.check_output([str(python),'-B','-c',code],env=env,text=True,timeout=20));validate_installed(rows)
 execute([python,'-B','-m','pip','--isolated','check'],'pip-check.log',60)
 receipt=dict(status='SOURCE_PROVENANCE_AND_PIP_CHECK_PASSED_NOT_HIP_QUALIFIED',installed=rows)
 (run/'INSTALLED.json').write_text(json.dumps(receipt,indent=2)+'\n');return receipt

if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--python',required=True);p.add_argument('--repositories',required=True);p.add_argument('--run',required=True);a=p.parse_args()
 print(json.dumps(install(a.python,a.repositories,a.run),indent=2))
