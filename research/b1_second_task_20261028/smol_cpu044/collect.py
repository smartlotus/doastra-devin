"""Finalize the bounded failed preparation, without network or native imports."""
from pathlib import Path
import ast, datetime, hashlib, importlib.metadata as md, json, shutil, subprocess, sys, zipfile

ROOT=Path(__file__).resolve().parents[3]
SRC=Path(__file__).resolve().parent
REP=ROOT/'reports/b1_second_task_20261028/smol_cpu044'
RUN=ROOT/'.runtime/smol_cpu044'
def write(name,obj): (REP/name).write_text(json.dumps(obj,indent=2),encoding='utf8')
def row(p):
    b=p.read_bytes()
    return dict(path=p.relative_to(ROOT).as_posix(),bytes=len(b),sha256=hashlib.sha256(b).hexdigest())

def main():
    timestamp=datetime.datetime.now(datetime.timezone.utc).isoformat()
    for p in SRC.glob('*.py'): ast.parse(p.read_text(encoding='utf8'))
    command=[sys.executable,'-I','-B','-X','utf8',str(SRC/'probe.py')]
    result=subprocess.run(command,capture_output=True,text=True,encoding='utf8')
    (REP/'PROBE_LOG.txt').write_text(result.stdout+result.stderr,encoding='utf8')
    write('VERIFICATION.json',dict(observed=timestamp,command=command,returncode=result.returncode,
         scope='Explicit missing-site refusal only; native checks NOT RUN',syntax_check='AST parsed all three source files',log=row(REP/'PROBE_LOG.txt')))
    wheel=ROOT/'webhelp/old/doastraforgpt_round2_colab_20261020/doastraforgpt_round2_colab_20261020/05_colab_deployment/environment_payload/lerobot-0.4.4-1doastra565be0384b32-py3-none-any.whl'
    with zipfile.ZipFile(wheel) as z:
        requirements=[x for x in z.read('lerobot-0.4.4.dist-info/METADATA').decode().splitlines() if x.startswith(('Requires-','Version:'))]
        sources=[dict(member=n,bytes=len(z.read(n)),sha256=hashlib.sha256(z.read(n)).hexdigest()) for n in z.namelist() if n.endswith('.py')]
    tokenizer=ROOT/'.runtime/smolvla_portable_processor_r1_20261021/fresh_a_d4ed1f02a0694988a9c1d18be97f5ba0/vlm/7b375e1b73b11138ff12fe22c8f2822d8fe03467'
    packages=['torch','numpy','datasets','pyarrow','pandas','transformers','huggingface-hub','tokenizers','torchvision','safetensors','packaging']
    versions={}
    for n in packages:
        try: versions[n]=md.version(n)
        except md.PackageNotFoundError: versions[n]=None
    write('DEPENDENCY_EVIDENCE.json',dict(observed=timestamp,interpreter=sys.executable,python=sys.version,
       isolated=sys.flags.isolated,no_user_site=sys.flags.no_user_site,host_versions=versions,
       wheel=row(wheel),wheel_requirements=requirements,wheel_python_members=sources,
       reused_sources=[row(ROOT/x) for x in ['research/b1_second_task_20261028/smol_adapter041/adapter.py','research/b1_second_task_20261028/smol_native042/probe.py','research/b1_second_task_20261028/smol_native042/wiring.py']],
       tokenizer_files=[row(tokenizer/n) for n in ['tokenizer.json','tokenizer_config.json','special_tokens_map.json'] if (tokenizer/n).is_file()],
       native_compatibility='NOT TESTED; no genuine new dependencies installed'))
    # Parse the candidate literal, without importing preparation/network code.
    tree=ast.parse((SRC/'prepare.py').read_text(encoding='utf8'))
    call=next(n.value for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='PINS' for t in n.targets))
    pins={k.arg:ast.literal_eval(k.value) for k in call.keywords}
    write('CANDIDATE_PINS.json',dict(status='UNRESOLVED_CANDIDATES_NOT_A_LOCK',pins=pins,wheel_sizes=None,expanded_sizes=None,feasibility='UNKNOWN: both first-package metadata attempts failed'))
    budget=dict(observed=timestamp,limit_bytes=512*1024**2,disk_floor_bytes=3*1024**3,root_reserved_bytes=36_450_000,
       metadata_actual_received_bytes=None,metadata_charged_upper_bytes=4_000_002,
       wheel_download_bytes=0,dependency_install_bytes=0,old_environment_copy_bytes=0,
       download_unknown_reason='Two failed bounded TLS response attempts; each charged2000001B rather than zero',
       initial_disk_free_bytes=5_236_453_376,final_disk_free_bytes=shutil.disk_usage(ROOT).free,
       runtime_files=[row(p) for p in RUN.rglob('*') if p.is_file()])
    write('BUDGET.json',budget)
    # Include self-ledger and delivery manifest sizes conservatively, no recursive hashes.
    write('DELIVERY_SHA256.json',{})
    for _ in range(3):
        files=[p for d in (SRC,REP,RUN) for p in d.rglob('*') if p.is_file()]
        budget.update(task_file_logical_bytes=sum(p.stat().st_size for p in files),
             task_file_cluster_rounded_upper_bytes=sum(((p.stat().st_size+4095)//4096)*4096 for p in files),
             final_disk_free_bytes=shutil.disk_usage(ROOT).free)
        budget['charged_download_plus_cluster_upper_bytes']=budget['metadata_charged_upper_bytes']+budget['task_file_cluster_rounded_upper_bytes']
        budget['budget_remaining_lower_bytes']=budget['limit_bytes']-budget['charged_download_plus_cluster_upper_bytes']
        budget['disk_floor_with_reserve_pass']=budget['final_disk_free_bytes']-budget['root_reserved_bytes']>=budget['disk_floor_bytes']
        write('BUDGET.json',budget)
        write('DELIVERY_SHA256.json',dict(files=[row(p) for d in (SRC,REP) for p in sorted(d.rglob('*')) if p.is_file() and p.name!='DELIVERY_SHA256.json'],excluded=['.runtime/smol_cpu044 (empty)','all environments/weights/credentials'],native_status='NOT_RUN'))
    print(json.dumps(dict(native='NOT_RUN',probe_exit=result.returncode,budget=budget),indent=2))

if __name__=='__main__':main()
