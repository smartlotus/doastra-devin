"""Prospective operational overlay on unchanged continuation012 preparation."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import sys
import remote_stop

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OUT = ROOT/'reports/b2_kaggle_20261026/runtime024'


def overlay(notebook, operational_sha):
    notebook = json.loads(json.dumps(notebook))
    cells = notebook['cells']
    if len(cells) != 1: raise ValueError('ORIGINAL_SINGLE_CELL_REQUIRED')
    source = ''.join(cells[0]['source'])
    original = "child=subprocess.Popen([sys.executable,'-B',str(bundle/'entry.py')]+"
    if source.count(original) != 1: raise ValueError('ORIGINAL_ENTRY_CALL_REQUIRED')
    replacement = ("if hashlib.sha256((bundle/'remote_stop024.py').read_bytes()).hexdigest()!="+repr(operational_sha)+
        ":raise ValueError('OPERATIONAL_SOURCE_CHANGED')\n"+
        "child=subprocess.Popen([sys.executable,'-B',str(bundle/'remote_stop024.py'),'run','--operational-sha256',"+
        repr(operational_sha)+",'--entry',str(bundle/'entry.py')]+")
    cells[0]['source'] = source.replace(original, replacement).splitlines(True)
    import ast
    ast.parse(''.join(cells[0]['source']))
    return notebook


def prepare(destination, bootstrap, stage=False):
    destination = Path(destination).resolve(); destination.relative_to(OUT.resolve())
    path = HERE.parent/'continuation012/prepare.py'
    spec = importlib.util.spec_from_file_location('b2_unchanged_012_prepare', path)
    prior = importlib.util.module_from_spec(spec); spec.loader.exec_module(prior)
    prior.OUT = OUT  # isolated module instance, no shared files/globals changed
    prior.prepare(destination, bootstrap, False)
    op_sha = remote_stop.sha(HERE/'remote_stop.py')
    notebook = overlay(prior.read(destination/'notebook.ipynb'), op_sha)
    (destination/'notebook.ipynb').write_text(json.dumps(notebook, indent=2), encoding='utf8')
    mapping = prior.read(destination/'PUBLIC_ASSET_MAPPING.json')
    mapping['files']['remote_stop024.py'] = prior.row(HERE/'remote_stop.py')
    (destination/'PUBLIC_ASSET_MAPPING.json').write_text(json.dumps(mapping, indent=2), encoding='utf8')
    value = prior.read(destination/'STAGING.json')
    value['files']['remote_stop024.py'] = {k: mapping['files']['remote_stop024.py'][k] for k in ('bytes', 'sha256')}
    value.update(notebook_sha256=prior.sha(destination/'notebook.ipynb'), staged=stage,
                 logical_bytes=sum(r['bytes'] for r in value['files'].values()))
    if stage:
        target = destination/'input'; target.mkdir()
        for name, row in mapping['files'].items():
            prior.consume.verify(row['path'], row)
            os.link(row['path'], target/name)
        prior.save(target/'dataset-metadata.json', dict(id=value['dataset_ref'].rsplit('/',1)[0],
            title=value['notebook_ref'].split('/')[1]+'-input', isPrivate=True, licenses=[dict(name='other')]))
        value['metadata_sha256'] = prior.sha(target/'dataset-metadata.json')
    (destination/'STAGING.json').write_text(json.dumps(value, indent=2), encoding='utf8')
    intent = prior.read(destination/'INTENT.json')
    prior.save(destination/'OPERATIONAL_REVISION.json', dict(revision='B2_RUNTIME024_REMOTE_COOPERATIVE_STOP',
        original_prepare_sha256=prior.sha(path), operational_sha256=op_sha,
        intent_sha256=remote_stop.digest(intent), stop_generation=remote_stop.generation(intent, op_sha),
        original_science_manifest_sha256=intent['hold008_manifest_sha256'],
        attempts=8, provider_seconds=2400, cooperative_stop_only=True, provider_release_verified=False))
    return value


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--destination', required=True)
    p.add_argument('--bootstrap', required=True); p.add_argument('--stage', action='store_true')
    a = p.parse_args(); print(json.dumps(prepare(a.destination, a.bootstrap, a.stage), indent=2))
