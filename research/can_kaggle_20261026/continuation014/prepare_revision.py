"""Render an explicit engineering notebook locally; never upload/submit."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
REPORT = ROOT/'reports/can_kaggle_20261026/continuation014'


def main():
    script = (HERE/'supervise.py').read_text()
    digest = hashlib.sha256(script.encode()).hexdigest()
    mount = '/kaggle/input/datasets/lotus30/can-cpu-restore-assets012'
    code = ('from pathlib import Path\nimport hashlib,subprocess,sys\n'
        'source = '+repr(script)+'\n'
        'expected = '+repr(digest)+'\n'
        'if hashlib.sha256(source.encode()).hexdigest()!=expected: raise ValueError("Wrapper source differs")\n'
        'wrapper=Path("/kaggle/working/can_cpu012_engineering014_wrapper.py")\n'
        'with wrapper.open("x") as stream: stream.write(source)\n'
        'result=subprocess.run([sys.executable,"-B",str(wrapper),"--bundle",'+repr(mount)+',"--config",'+repr(mount+'/CONFIG.json')+',"--wrapper-sha256",expected])\n'
        'if result.returncode: raise RuntimeError("CPU restore/finalization failed; preserve all outputs, never replay")\n')
    compile(code, 'can_engineering014_notebook', 'exec')
    notebook=dict(cells=[dict(cell_type='markdown',metadata={},source=[
        '# Can CPU012 engineering finalization revision014\n',
        'Original CPU restore only; no science. Host STOP transport and provider release remain unresolved.\n']),
        dict(cell_type='code',metadata={},execution_count=None,outputs=[],source=code.splitlines(keepends=True))],
        metadata=dict(kernelspec=dict(display_name='Python 3',language='python',name='python3'),
            language_info=dict(name='python'),accelerator='none'),nbformat=4,nbformat_minor=5)
    for name, value in [('notebook014.ipynb',notebook),('ENGINEERING_BINDING.json',dict(
        status='LOCAL_ENGINEERING_REVISION_NOT_LAUNCH_ADMITTED',wrapper_sha256=digest,
        original_config_sha256='38c6a767def38d6e37cab20ba942ab54978e2a5ef85d438c3c36059cbb7f5113',
        original_source_manifest_sha256='7aaad4ef6781f9ec8ca6e960d34cad455d69e38afbdfc93ff73cc0d6d4dbc80f',
        provider_seconds=2400,work_seconds=2040,owned_exit_reserve_seconds=30,
        archive_seconds=300,provider_persistence_reserve_seconds=30,
        original_notebook_sha256=hashlib.sha256((ROOT/'.runtime/can_kaggle_20261026/runtime012_stage/notebook.ipynb').read_bytes()).hexdigest(),
        notebook_source_sha256=hashlib.sha256(code.encode()).hexdigest(),
        remote_stop_transport=False,resource_release_verified=False,
        original_sources_unchanged=True,provider_calls=0))]:
        target=REPORT/name
        with target.open('x') as stream: json.dump(value,stream,indent=2);stream.write('\n')
    print(digest)


if __name__=='__main__': main()
