"""Local notebook assembly with existing hold008 owned-child timeout pattern."""
import argparse
import ast
import json
from pathlib import Path
import binding

HERE=Path(__file__).resolve().parent

def notebook(intent_path,mounts,destination):
    intent=binding.validate_intent(binding.read(intent_path))
    for key in ('bundle','intent','old_bundle','transport','bootstrap'):
        if not Path(mounts[key]).is_relative_to('/kaggle/input'):raise ValueError('ACTUAL_INPUT_MOUNTS_REQUIRED')
    files={n:binding.sha(HERE/n) for n in ('binding.py','entry.py')}
    args=['--intent',mounts['intent'],'--intent-digest',binding.digest(intent),
        '--old-bundle',mounts['old_bundle'],'--transport',mounts['transport'],
        '--bootstrap',mounts['bootstrap'],'--bootstrap-sha256',mounts['bootstrap_sha256'],
        '--private','/tmp/b2-hold009-'+intent['nonce']]
    code=f'''# Public source binding only. Bootstrap body is never embedded or printed.
from pathlib import Path
import hashlib,subprocess,sys,os,signal
bundle=Path({mounts['bundle']!r})
for name,expected in {files!r}.items():
    if hashlib.sha256((bundle/name).read_bytes()).hexdigest()!=expected:raise ValueError('SOURCE_CHANGED')
child=subprocess.Popen([sys.executable,'-B',str(bundle/'entry.py')]+{args!r},start_new_session=True)
try:
    rc=child.wait(timeout=2385)
except subprocess.TimeoutExpired:
    os.killpg(child.pid,signal.SIGTERM)
    try:child.wait(timeout=10)
    except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGKILL);child.wait(timeout=5)
    raise RuntimeError('Original2400 outer bound; no replay')
if rc:raise RuntimeError('Hold009 failed; no replay')
'''
    ast.parse(code)
    binding.write(destination,dict(nbformat=4,nbformat_minor=5,metadata=dict(accelerator='none',
        kernelspec=dict(name='python3',display_name='Python 3',language='python')),
        cells=[dict(cell_type='code',metadata={},execution_count=None,outputs=[],source=code.splitlines(True))]))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--intent',required=True);p.add_argument('--mounts',required=True);p.add_argument('--notebook',required=True)
    a=p.parse_args();notebook(a.intent,binding.read(a.mounts),a.notebook)
