"""Finite evidence collector: synthetic tests + real native import probe."""
from pathlib import Path
import datetime
import hashlib
import importlib.metadata
import json
import subprocess
import sys
import zipfile

ROOT=Path(__file__).resolve().parents[3]
HERE=Path(__file__).resolve().parent
REPORT=ROOT/'reports/b1_second_task_20261028/smol_native042'

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    REPORT.mkdir(exist_ok=True,parents=True)
    results=[]
    for name,module in [('SYNTHETIC_TEST','test_wiring'),('NATIVE_PROBE','probe')]:
        cmd=[sys.executable,'-B','-m','research.b1_second_task_20261028.smol_native042.'+module]
        result=subprocess.run(cmd,cwd=ROOT,capture_output=True,text=True,timeout=120)
        log=REPORT/(name+'.txt');log.write_text(result.stdout+result.stderr,encoding='utf-8')
        results.append(dict(command=cmd,exit_code=result.returncode,log=str(log.relative_to(ROOT)),sha256=sha(log)))
    from .probe import WHEEL,TOKENIZER
    with zipfile.ZipFile(WHEEL) as z:
        native=[dict(member=n,sha256=hashlib.sha256(z.read(n)).hexdigest(),
                     extracted_equal=(HERE/'_vendor'/n).read_bytes()==z.read(n))
                for n in z.namelist() if n.endswith('.py')]
    packages={}
    for name in ('numpy','torch','torchvision','pyarrow','datasets','huggingface_hub','transformers','tokenizers','safetensors'):
        try: packages[name]=importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:packages[name]=None
    sources=[HERE/n for n in ('.gitignore','probe.py','wiring.py','test_wiring.py','verify.py')]
    sources += [ROOT/'research/b1_second_task_20261028/smol_adapter041/adapter.py',
                ROOT/'research/smolvla_repair_20261018/core.py', WHEEL]
    files=[p for p in HERE.rglob('*') if p.is_file()]
    record=dict(observed_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),results=results,
                real_native_config=False,real_native_processor=False,real_native_model_forward=False,
                pretrained_forward=False,closed_loop=False,synthetic_tests=3,
                installed_host_versions=packages,probe_numpy_override='1.26.4 copied from existing project package',
                native_source_members=native,
                sources=[dict(path=str(p.relative_to(ROOT)),bytes=p.stat().st_size,sha256=sha(p)) for p in sources],
                tokenizer_files=[dict(path=str(p.relative_to(ROOT)),bytes=p.stat().st_size,sha256=sha(p)) for p in TOKENIZER.iterdir() if p.is_file()],
                research_directory=dict(files=len(files),bytes=sum(p.stat().st_size for p in files)),
                outcome='PARTIAL_NATIVE_DEPENDENCY_BLOCKED')
    (REPORT/'VERIFICATION.json').write_text(json.dumps(record,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(outcome=record['outcome'],commands=[r['exit_code'] for r in results])))
    return 2

if __name__=='__main__':sys.exit(main())
