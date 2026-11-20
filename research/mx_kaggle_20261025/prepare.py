"""Add an independent MX joint-environment adapter to the verified source packet."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tarfile

from .environment import CONTRACT_SHA, PACKET_SHA, NATIVE_METADATA_SHA, ARCHIVES, inside, read

ROOT = Path(__file__).resolve().parents[2]
ORIGINAL = ROOT / '.runtime/mx_formal_archive_20261024/packet003'
ADDITIONS = (
    'research/mx_kaggle_20261025/environment.py',
    'research/mx_kaggle_20261025/bounded.py',
    'research/mx_kaggle_20261025/execute.py',
    'research/pusht_formal_eval_20261024/restore_environment.py',
    'research/pusht_formal_eval_20261024/ledger.py',
    'research/pusht_formal_eval_20261024/design.py',
    'research/pusht_dataset192_cloud_20261022/common.py',
)


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def prepare(output):
    output = Path(output).resolve()
    output.relative_to(ROOT / '.runtime')
    source = ORIGINAL / 'SOURCE_PACKET.tar'
    prepared = read(ORIGINAL / 'PREPARED.json')
    if (sha(source) != PACKET_SHA or prepared['source_packet_sha256'] != PACKET_SHA
            or prepared['contract_sha256'] != CONTRACT_SHA):
        raise ValueError('Original MX packet003 differs')
    metadata_source = ROOT / 'reports/act_time_20261021/formal_archive_actual001/qualification_source/NATIVE_ENVIRONMENT_ARCHIVE.json'
    if sha(metadata_source) != NATIVE_METADATA_SHA:
        raise ValueError('Native archive evidence differs')
    # Output never mutates or nests inside the frozen source packet.
    if output == ORIGINAL or ORIGINAL in output.parents or output in ORIGINAL.parents:
        raise ValueError('Independent adaptation directory required')
    output.mkdir(parents=True, exist_ok=False)
    cold = output / 'cold'
    cold.mkdir()
    with tarfile.open(source) as archive:
        members = archive.getmembers()
        if len(members) != len(prepared['files']) or {m.name for m in members} != set(prepared['files']):
            raise ValueError('Original MX source inventory differs')
        for member in members:
            ref = prepared['files'][member.name]
            if not member.isfile() or member.size != ref['bytes']:
                raise ValueError('Original MX member differs')
            dest = inside(cold, member.name)
            dest.parent.mkdir(parents=True, exist_ok=True)
            with archive.extractfile(member) as src, dest.open('xb') as dst:
                dst.write(src.read())
            if sha(dest) != ref['sha256']:
                raise ValueError('Original MX extracted bytes differ')
    for name in ADDITIONS:
        dest = inside(cold, name)
        dest.parent.mkdir(parents=True, exist_ok=True)
        with dest.open('xb') as stream:
            stream.write((ROOT / name).read_bytes())
    (cold / 'MX_NATIVE_ARCHIVE.json').write_bytes(metadata_source.read_bytes())
    files = {p.relative_to(cold).as_posix(): dict(bytes=p.stat().st_size, sha256=sha(p))
             for p in sorted(cold.rglob('*')) if p.is_file()}
    plan = dict(status='MX_ENVIRONMENT_ADAPTER_PREPARED_NOT_CLOUD_QUALIFIED',
        original_source_packet_sha256=PACKET_SHA, contract_sha256=CONTRACT_SHA,
        files=files, archives=ARCHIVES, original_files_preserved=True,
        actual_model_constructions=0, actual_optimizer_updates=0, actual_native_calls=0,
        pending=['actual joint Linux installation', 'provider input/publication integration',
                 'original full input restore', 'same-runtime MX prefix', 'formal execution and release'])
    (cold / 'MX_ENVIRONMENT.json').write_text(json.dumps(plan, indent=2) + '\n', encoding='utf8')
    code = """import sys
from pathlib import Path
sys.path.insert(0,sys.argv[1])
from research.mx_kaggle_20261025.environment import verify_packet,check_source
from research.mx_kaggle_20261025.execute import sources
from research.act_time_mix_20261021.formal_v1 import cloud_inputs,inputs,train,job,prefix,native
p=Path(sys.argv[1]);metadata,_=verify_packet(p,sys.argv[2])
sources(p,sys.argv[2])
compile(check_source(metadata),'CHECK_ENVIRONMENT.py','exec')
assert train.ready is inputs.ready
cloud_inputs.metadata_ready(p,inputs.read(p/'MX_CONTRACT.json'),inputs.read(p/'INPUT_DOWNLOADS.json'))
print('MX_JOINT_ADAPTER_COLD_IMPORT_AND_METADATA_PASS')
"""
    child = subprocess.run([sys.executable, '-I', '-B', '-c', code, str(cold), sha(cold / 'MX_ENVIRONMENT.json')],
        cwd=output, capture_output=True, text=True, timeout=60)
    check = dict(returncode=child.returncode, stdout=child.stdout, stderr=child.stderr)
    (output / 'COLD_CHECK.json').write_text(json.dumps(check, indent=2), encoding='utf8')
    if child.returncode:
        raise RuntimeError('MX adapter isolated source check failed; evidence retained')
    result = dict(status=plan['status'], environment_plan_sha256=sha(cold / 'MX_ENVIRONMENT.json'),
        original_source_packet_sha256=PACKET_SHA, contract_sha256=CONTRACT_SHA,
        original_files=len(prepared['files']), added_files=len(files)-len(prepared['files']),
        cold_check=check, original_files_preserved=True, provider_calls=0,
        actual_model_constructions=0, actual_optimizer_updates=0, actual_native_calls=0,
        pending=plan['pending'])
    (output / 'PREPARED.json').write_text(json.dumps(result, indent=2)+'\n', encoding='utf8')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', required=True)
    print(json.dumps(prepare(parser.parse_args().output), indent=2))
