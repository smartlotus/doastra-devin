"""Build the local CPU-only handoff; never execute scientific diagnosis."""
import datetime
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import zipfile
from .intake import receive, sha

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
OUT = ROOT/'reports/b2_kaggle_20261026'


def save(name, value):
    with (OUT/name).open('x', encoding='utf-8') as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False)
        stream.write('\n')


def main():
    acceptance = ROOT/'reports/b1_confirmed_bootstrap_20261024/run001/FINAL_ACCEPTANCE_RECOVERED.json'
    archive = ROOT/'.runtime/b1_confirmed_bootstrap_20261024/private_run001/STUDENT_RESULT.tar'
    expected = 'aff9223e7f2ff5728478a4613dd0586bed44d57e59a38ea1982f15eba27b4ffb'
    save('SOURCE_RECEIPT_001.json', receive(archive, acceptance, expected))
    sources = [
        'webhelp/old/doastraforgpt_round2_colab_20261020/doastraforgpt_round2_colab_20261020/03_branch2_cubelift/B2_CUBELIFT_AI_EXECUTION_PLAN.md',
        'reports/branch2_student_one_20261022/RESULT_REPORT.md',
        'reports/branch2_student_one_20261022/SOURCE_HANDOFF.json',
        'reports/branch2_student_one_20261022/incremental.py',
        'reports/b1_remaining_20261024/DOSE30_BEHAVIOR_DIAGNOSIS_001.json',
        'reports/b1_remaining_20261024/VERIFIED_PREDECESSOR_001.json',
        'reports/branch2_expert_batch04_20261023/INPUT_READBACK.json',
        'reports/branch2_expert_batch04_20261023/FETCH_FAILURE_001.json',
        'research/b1_formal30_20261024/student_result.py',
        'research/b1_formal30_20261024/native_audit.py',
    ]
    save('INPUT_IDENTITIES_001.json', {p: dict(bytes=(ROOT/p).stat().st_size, sha256=sha(ROOT/p)) for p in sources})
    reads = json.loads((ROOT/sources[6]).read_bytes())
    inventory = []
    for obj in reads['objects']:
        p = ROOT/obj['cache_path']
        actual = dict(bytes=p.stat().st_size, sha256=sha(p)) if p.is_file() else None
        inventory.append(dict(name=obj['name'], path=str(p), expected=obj['ref'], actual=actual,
                              verified=actual is not None and actual['bytes'] == obj['ref']['bytes']
                              and actual['sha256'] == obj['ref']['sha256']))
    partial = ROOT/'.runtime/b2_expert_batch04_20261023/944104.tar'
    save('EXPERT_INTAKE_AVAILABILITY_001.json', dict(status='INCOMPLETE_NO_SCIENTIFIC_REPROCESSING',
         verified_objects=sum(r['verified'] for r in inventory), listed_objects=len(inventory),
         original_expected_objects=41, original_readback_status=reads['status'], objects=inventory,
         truncated_object=dict(path=str(partial), bytes=partial.stat().st_size, sha256=sha(partial)),
         next='Existing public Drive owner restores remaining original exact objects; never replay expert collection.'))
    packet = OUT/'cpu_source_packet_001.zip'
    names = ['intake.py', 'diagnostic.py', 'predicate_core.py', 'README.md']
    with zipfile.ZipFile(packet, 'x', compression=zipfile.ZIP_DEFLATED) as z:
        for name in names:
            z.write(HERE/name, name)
    cold = OUT/'cold_import001'
    cold.mkdir()
    with zipfile.ZipFile(packet) as z:
        for name in names:
            (cold/name).write_bytes(z.read(name))
    command = [sys.executable, '-B', '-c', 'import intake,diagnostic; print("CPU_IMPORT_PASS_NO_MODEL_SIMULATOR_PROVIDER")']
    run = subprocess.run(command, cwd=cold, text=True, capture_output=True)
    save('DEPLOYMENT_001.json', dict(packet=str(packet), bytes=packet.stat().st_size,
         sha256=sha(packet), files={name: sha(HERE/name) for name in names},
         cold_import=dict(command=command, cwd=str(cold), exit_code=run.returncode,
                          stdout=run.stdout, stderr=run.stderr), launchable=False,
         reason='CPU package only; no new source-bound scientific scope or provider task assigned.'))
    if run.returncode:
        raise RuntimeError('Cold import failed; original evidence retained')
    save('IMPLEMENTATION_IDENTITIES_001.json', {p.name:dict(bytes=p.stat().st_size, sha256=sha(p))
          for p in sorted(HERE.iterdir()) if p.is_file()})
    print(json.dumps(dict(status='LOCAL_DELIVERY_BUILT', observed_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                         packet_sha256=sha(packet), expert_verified_objects=sum(r['verified'] for r in inventory))))


if __name__ == '__main__':
    main()
