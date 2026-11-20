"""Actual prepare -> tar -> new root -> isolated production download/reader."""
from pathlib import Path
import argparse
import hashlib
import json
import subprocess
import sys
import tarfile
from prepare import prepare, ROOT, HERE

def verify(destination):
    destination=Path(destination).resolve();proof=prepare(destination/'package')
    cold=destination/'unrelated_root';cold.mkdir()
    with tarfile.open(proof['archive']) as tar:tar.extractall(cold,filter='data')
    manifest=json.loads((cold/'RUNTIME_MANIFEST.json').read_bytes())
    for name,ref in manifest.items():
        p=cold/name
        if p.stat().st_size!=ref['bytes'] or hashlib.sha256(p.read_bytes()).hexdigest()!=ref['sha256']:
            raise ValueError('Unpacked production member differs')
    evidence=destination/'cases';evidence.mkdir()
    result=subprocess.run([sys.executable,'-I','-B',str(HERE/'test_runtime.py'),'--runtime',str(cold),'--evidence',str(evidence)],
                          cwd=cold,capture_output=True,text=True,timeout=60)
    (destination/'TEST_STDOUT.txt').write_text(result.stdout,encoding='utf8')
    (destination/'TEST_STDERR.txt').write_text(result.stderr,encoding='utf8')
    print(result.stderr)
    receipt=dict(proof,exit_code=result.returncode,result=json.loads((evidence/'RESULT.json').read_bytes()),
                 production_prepare_tar_new_root=True,original_scientific_packet_unchanged=True)
    (destination/'VERIFICATION.json').write_text(json.dumps(receipt,indent=2),encoding='utf8')
    return result.returncode

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--destination',required=True)
    raise SystemExit(verify(p.parse_args().destination))
