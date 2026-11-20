"""Create execution091 from execution085 for the analysis003 experiment.

Only the bindings change: the scope path and hash, the bundle revision, the phase and work
directory names, the worker path, and the receipt template's scope/seconds/chunk caps. The
build script keeps execution085's assertions verbatim; only its output names move.
"""
import hashlib
import json
import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parents[2]
SRC = ROOT / 'research/b2_kaggle_20261029/execution085'
DST = ROOT / 'research/b2_kaggle_20261029/execution091'

OLD_BUNDLE = 'reports/b2_kaggle_20261026/student_forward073/revision002/final001'
NEW_BUNDLE = 'reports/b2_kaggle_20261026/student_forward073/revision003/final001'
OLD_SCOPE = 'reports/b2_kaggle_20261026/student_forward066/SCOPE_PREPARED_004.json'
NEW_SCOPE = 'reports/b2_kaggle_20261026/student_forward090/SCOPE_PREPARED_005.json'


def sha(path):
    return hashlib.sha256((ROOT / path).read_bytes()).hexdigest()


def main():
    if DST.exists():
        raise SystemExit('execution091 already exists; refusing to overwrite')
    DST.mkdir(parents=True)

    execute = (SRC / 'execute.py').read_text(encoding='utf-8')
    pairs = [
        (OLD_SCOPE, NEW_SCOPE),
        ('83f04b558421b9e75f9ae27abb7206b307836df68a324569246b562e6bfc4e00', sha(NEW_SCOPE)),
        (OLD_BUNDLE, NEW_BUNDLE),
        ("phase = 'forward066'", "phase = 'forward090'"),
        ("work/'forward066'", "work/'forward090'"),
        ('student_forward066/worker.py', 'student_forward090/worker.py'),
        ('EXECUTION085.json', 'EXECUTION091.json'),
        ('Root-admitted cloud execution of unchanged forward066',
         'Root-admitted cloud execution of unchanged forward090'),
    ]
    for old, new in pairs:
        if old not in execute:
            raise SystemExit('execute.py is missing: ' + old[:60])
        execute = execute.replace(old, new)
    if 'forward066' in execute or 'SCOPE_PREPARED_004' in execute:
        raise SystemExit('execute.py still mentions the old phase or scope')
    (DST / 'execute.py').write_text(execute, encoding='utf-8')

    build = (SRC / 'build.py').read_text(encoding='utf-8')
    for old, new in [('execution085', 'execution091'), ('DEPLOYMENT085_FILES', 'DEPLOYMENT091_FILES'),
                     ('EXECUTION085.zip', 'EXECUTION091.zip')]:
        if old not in build:
            raise SystemExit('build.py is missing: ' + old)
        build = build.replace(old, new)
    (DST / 'build.py').write_text(build, encoding='utf-8')

    template = json.loads((SRC / 'ROOT_RECEIPT_TEMPLATE.json').read_bytes())
    template['scope_sha256'] = sha(NEW_SCOPE)
    template['worker_seconds'] = 900
    template['max_chunks'] = 300
    (DST / 'ROOT_RECEIPT_TEMPLATE.json').write_text(
        json.dumps(template, indent=2, sort_keys=True) + '\n', encoding='utf-8')

    binding = json.loads((SRC / 'SOURCE_BINDING.json').read_bytes())
    updated, dropped = {}, []
    for name, recorded in binding.items():
        target = name.replace(OLD_BUNDLE, NEW_BUNDLE)
        current = sha(target)
        if OLD_BUNDLE not in name and current != recorded:
            raise SystemExit('shared source drifted: ' + name)
        updated[target] = current
    (DST / 'SOURCE_BINDING.json').write_text(
        json.dumps(updated, indent=1, sort_keys=True) + '\n', encoding='utf-8')
    print(json.dumps({'binding_entries': len(updated), 'dropped': dropped,
                      'scope_sha256': template['scope_sha256'],
                      'bundle': NEW_BUNDLE}, indent=1, sort_keys=True))


if __name__ == '__main__':
    main()
