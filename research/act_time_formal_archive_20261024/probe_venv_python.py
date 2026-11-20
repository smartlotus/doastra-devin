"""Linux-only real venv regression; no training/native imports or execution."""
import ast
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import venv


def probe(base):
    if sys.platform!='linux':
        raise RuntimeError('Real Linux required')
    base=Path(base).resolve()
    base.mkdir(parents=True,exist_ok=False)
    source=Path(__file__).with_name('cloud_entry.py')
    tree=ast.parse(source.read_text())
    # Execute the exact production helper without importing scientific packages.
    function=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='restored_python')
    namespace={'Path':Path}
    exec(compile(ast.Module(body=[function],type_ignores=[]),str(source),'exec'),namespace)
    env=base/'joint_environment/venv'
    venv.EnvBuilder(with_pip=False,symlinks=True).create(env)
    lexical=env/'bin/python'
    try:
        lexical.resolve().relative_to(base)
    except ValueError:
        old_rejects=True
    else:
        old_rejects=False
    assert old_rejects, 'Fixture must reproduce original containment failure'
    accepted=namespace['restored_python'](base,str(lexical))
    actual=json.loads(subprocess.check_output([str(accepted),'-B','-c',
        'import sys,json; print(json.dumps(dict(prefix=sys.prefix,executable=sys.executable)))'],text=True))
    assert actual==dict(prefix=str(env),executable=str(lexical)), actual
    try:
        namespace['restored_python'](base,str(lexical.resolve()))
    except ValueError:
        system_rejected=True
    else:
        raise AssertionError('System interpreter accepted')
    result=dict(status='REAL_LINUX_VENV_ENTRYPOINT_PASS',old_containment_rejects=old_rejects,
        system_interpreter_rejected=system_rejected,actual_python=actual,
        source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        scientific_calls=0,coverage='Exact production helper and real subprocess; not full cold bootstrap or native qualification')
    (base/'RESULT.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result))


if __name__=='__main__':
    probe(sys.argv[1])
