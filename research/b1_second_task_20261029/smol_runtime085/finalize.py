"""Capture local verification; does not execute the cloud probe."""
from pathlib import Path
import ast
import datetime
import hashlib
import json
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OUT = ROOT / 'reports/b1_second_task_20261029/smol_runtime085'

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def write(n, o):
    (OUT/n).write_text(json.dumps(o, indent=2)+'\n', encoding='utf-8')

def main():
    cmd = [sys.executable, '-I', '-B', str(HERE/'test_runtime.py')]
    r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=30)
    syntax = []
    for p in sorted(HERE.glob('*.py')):
        ast.parse(p.read_text(encoding='utf-8'), filename=str(p))
        syntax.append(str(p.relative_to(ROOT)))
    write('VERIFICATION.json', dict(command=cmd, returncode=r.returncode, stdout=r.stdout,
        stderr=r.stderr, syntax_checked=syntax, cloud_probe_run=False, model_constructions=0,
        training_updates=0, native_steps=0, downloads=0, installations=0, provider_writes=0))
    assert r.returncode == 0, r.stderr
    write('REPORT.json', dict(schema='smol-runtime085-delivery-v1',
        observed=datetime.datetime.now(datetime.timezone.utc).isoformat(), status='PREPARED_OFFLINE_VERIFIED_NOT_EXECUTED',
        owner='smol_runtime subagent; Root owns all external actions and Git',
        differences=dict(add_exact=2, retain_cloud_exact=8), additional_full_extras_gaps=['num2words','docopt'],
        verification=dict(harmless_tests=5, passed=5, cloud=False, model=False, training=False, native=False),
        budget=dict(probe_seconds=120, external_kill_grace_seconds=5, retries=0, optimizer_updates=0, native_steps=0),
        next_root_action='Verify source/input hashes; freeze a named cloud restore + two-wheel acquisition/install stage and fresh admission, then execute README exact bounded runtime command once.',
        full_model_next='Freeze and validate num2words/docopt closure and exact local tokenizer/model/data assets before any processor/model construction or forward.',
        scope='Only research/b1_second_task_20261029/smol_runtime085 and reports/b1_second_task_20261029/smol_runtime085 were written.',
        mandatory_read=['AGENTS.md','.agents/skills/doastra-research/SKILL.md', 'references/science-first.md',
                        'references/runtime-capabilities.md','references/project-map.md','references/gpu-coexistence.md',
                        '.ops/PROJECT.md','docs/SINGLE_CONVERSATION_WORKFLOW.md','pipeline-ops/SKILL.md'],
        scientific_status='No new student behavior or method efficacy evidence; historical caps/STOP/UNKNOWN preserved.'))
    write('SOURCE_SHA256.json', [dict(path=str(p.relative_to(ROOT)), bytes=p.stat().st_size, sha256=sha(p)) for p in sorted(HERE.iterdir()) if p.is_file()])
    delivery = [p for folder in [HERE, OUT] for p in sorted(folder.iterdir()) if p.is_file() and p.name != 'DELIVERY_SHA256.json']
    write('DELIVERY_SHA256.json', [dict(path=str(p.relative_to(ROOT)), bytes=p.stat().st_size, sha256=sha(p)) for p in delivery])
    print(json.dumps(dict(status='PASS', tests=5, source_files=len(syntax), delivery_files=len(delivery))))

if __name__ == '__main__':
    main()
