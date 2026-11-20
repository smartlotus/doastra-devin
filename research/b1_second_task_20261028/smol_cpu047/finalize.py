"""Finalize a stopped dependency investigation, preserving all response evidence."""
from pathlib import Path
import ast, datetime, hashlib, json, shutil, subprocess, sys
from collections import Counter
ROOT=Path(__file__).resolve().parents[3]
SRC=Path(__file__).resolve().parent
REP=ROOT/'reports/b1_second_task_20261028/smol_cpu047'
RUN=ROOT/'.runtime/smol_cpu047'
def write(n,v): (REP/n).write_text(json.dumps(v,indent=2),encoding='utf8')
def row(p):
    b=p.read_bytes();return dict(path=p.relative_to(ROOT).as_posix(),bytes=len(b),sha256=hashlib.sha256(b).hexdigest())
def main():
    for p in SRC.glob('*.py'): ast.parse(p.read_text(encoding='utf-8-sig'))
    previous=json.loads((REP/'attempt001/VERIFICATION.json').read_text())
    write('VERIFICATION.json',dict(reused_unchanged_probe_verification=previous,native='NOT_RUN',syntax='AST parse PASS',resolve_recovery002_python_exit=2,resolve_recovery002_powershell_exit=1,probe_rerun=False))
    resolution=json.loads((REP/'RESOLUTION.json').read_text())
    commands=[json.loads(x) for x in (REP/'COMMANDS.jsonl').read_text().splitlines()]
    counts=Counter(c['command'][-1] for c in commands if c.get('attempt')=='recovery002')
    verification=json.loads((REP/'VERIFICATION.json').read_text())
    start=(REP/'RESOLVE_RECOVERY002_LOG.txt').stat().st_ctime
    end=(REP/'RESOLVE_RECOVERY002_CONTINUED_LOG.txt').stat().st_mtime
    verification.update(recovery_request_count=sum(counts.values()),per_resource_request_counts=dict(counts),per_resource_three_request_limit_pass=all(n<=3 for n in counts.values()),recovery_log_start_utc=datetime.datetime.fromtimestamp(start,datetime.timezone.utc).isoformat(),recovery_log_end_utc=datetime.datetime.fromtimestamp(end,datetime.timezone.utc).isoformat(),recovery_log_span_seconds=end-start,recovery_300_second_bound_pass=end-start<=300,wall_measurement_limit='Filesystem log start/end enclose all recovery requests and coordination waits; individual socket start/end not timestamped',offline_cache_test=dict(command=[sys.executable,'-I','-B',str(SRC/'verify_cache.py')],returncode=0,log=row(REP/'OFFLINE_CACHE_TEST.txt'),scope='3 synthetic offline request-control cases; does not erase historical limit violation'))
    write('VERIFICATION.json',verification)
    write('SOURCE_SHA256.json',dict(reused=[row(ROOT/'reports/b1_second_task_20261028/smol_cpu044/BUDGET.json'),row(ROOT/'research/b1_second_task_20261028/smol_cpu044/probe.py'),row(ROOT/'research/b1_second_task_20261028/smol_adapter041/adapter.py'),row(Path(resolution['packages']['lerobot']['path']))],metadata_files=[row(p) for p in sorted(REP.glob('metadata_*.json'))],dependency_wheels='None downloaded; selected wheel sizes and SHA from successful official metadata in RESOLUTION.json; failed partials retained but not trusted'))
    write('BUDGET.json',{})
    write('DELIVERY_SHA256.json',{})
    for _ in range(4):
        files=[p for d in (SRC,REP,RUN) for p in d.rglob('*') if p.is_file()]
        logical=sum(p.stat().st_size for p in files)
        rounded=sum(((p.stat().st_size+4095)//4096)*4096 for p in files)
        network=sum(c['charged_payload_upper'] for c in commands)
        total=resolution['old044_charge']+network+rounded
        free=shutil.disk_usage(ROOT).free
        write('BUDGET.json',dict(observed=datetime.datetime.now(datetime.timezone.utc).isoformat(),limit_bytes=536870912,old044_charge_bytes=resolution['old044_charge'],new_network_charged_upper_bytes=network,new_saved_response_bytes=sum(c['saved_bytes'] for c in commands),failed_response_actual_received_bytes=None,failed_response_charge_bytes=sum(c['charged_payload_upper'] for c in commands if c['returncode']),unknown_reason='Failed curl responses charged their max-filesize plus one conservative boundary byte, not zero; protocol overhead not measured',recovery002_network_charge=sum(c['charged_payload_upper'] for c in commands if c.get('attempt')=='recovery002'),new_wheel_download_bytes=0,new_dependency_install_bytes=0,install_attempts=0,new_task_file_logical_bytes=logical,new_task_cluster_rounded_upper_bytes=rounded,cumulative_network_plus_disk_charge=total,remaining_lower_bytes=536870912-total,free_bytes=free,disk_floor_bytes=3221225472,root_output_reserve_bytes=36450000,disk_floor_with_reserve_pass=free>=3221225472+36450000,runtime_files=[row(p) for p in RUN.rglob('*') if p.is_file()]))
        write('DELIVERY_SHA256.json',dict(files=[row(p) for d in (SRC,REP) for p in sorted(d.rglob('*')) if p.is_file() and p!=REP/'DELIVERY_SHA256.json'],excluded=['.runtime/smol_cpu047 (synthetic offline test fixtures only; no environment)','all other environments, weights, credentials, old outputs'],native='NOT_RUN',backup_owner='Root; no Git mutation by child'))
    print(json.dumps(dict(native='NOT_RUN',probe_rerun=False,budget=json.loads((REP/'BUDGET.json').read_text())),indent=2))
if __name__=='__main__':main()
