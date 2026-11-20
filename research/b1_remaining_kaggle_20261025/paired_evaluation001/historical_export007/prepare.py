"""Build the historical CPU export using the accepted005 outer runtime."""
import ast
import copy
import hashlib
import json
from pathlib import Path
from . import source
from ..export_cpu001.revision005 import prepare as old
from ..export_cpu001.revision006.prepare import assignment

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
PREFIX = 'research/b1_remaining_kaggle_20261025/paired_evaluation001/'
DATASET = 'lotus30/b1-historical886101-input007'
ARCHIVE = ROOT / '.runtime/b1_remaining_kaggle_20261025/historical_curve001/provider.tar'
EVIDENCE = ROOT / '.runtime/b1_remaining_20261024/integration003/package/evidence/predecessor/STUDENT_RESULT.tar'
INPUTS = ROOT / '.runtime/b1_remaining_kaggle_20261025/original_inputs001'


def generated():
    old.validate()
    text = (old.HERE / 'worker.py').read_bytes().decode()
    tree = ast.parse(text)
    node = assignment(tree, 'OVERLAY')
    overlay = ast.literal_eval(node.value)
    # Preserve original bootstrap/environment files; replace only the caller.
    for relative in ['historical_export007/source.py', 'historical_export007/bridge.py',
                     'export_cpu001/revision005/serializer_adapter.py']:
        raw = (HERE.parent / relative).read_bytes()
        overlay[PREFIX + relative] = dict(text=raw.decode(), sha256=hashlib.sha256(raw).hexdigest())
    lines = text.splitlines(True)
    old_final = assignment(tree, 'FINAL_BINDING')
    for item, replacement in sorted([(node, 'OVERLAY=' + repr(overlay) + '\n'),
                                     (old_final, '')], key=lambda row: row[0].lineno, reverse=True):
        lines[item.lineno-1:item.end_lineno] = [replacement]
    text = ''.join(lines)
    marker = "receipts=[p for p in Path('/kaggle/input').rglob('B1_PREDECESSOR_ACCEPTANCE.json')"
    if text.count(marker) != 1:
        raise ValueError('Original mounted-final entry changed')
    text = text[:text.index(marker)]
    text += "\n" + '''historical=[p for p in Path('/kaggle/input').rglob('historical_checkpoint.tar') if hashlib.file_digest(p.open('rb'),'sha256').hexdigest()==HISTORICAL_SHA]
assert len(historical)==1,'Exactly one historical checkpoint archive required'
archive=historical[0];evidence=archive.with_name('historical_evidence.tar')
assert evidence.is_file() and hashlib.file_digest(evidence.open('rb'),'sha256').hexdigest()==EVIDENCE_SHA
run="from research.b1_remaining_kaggle_20261025.paired_evaluation001.historical_export007.bridge import export;import sys;export(*sys.argv[1:])"
subprocess.run([str(python),'-B','-c',run,str(archive),str(evidence),str(dataset),'/kaggle/working/b1_export_cpu001/export'],cwd=base,env=env,check=True)
'''.replace('HISTORICAL_SHA', repr(source.ARCHIVE_SHA)).replace('EVIDENCE_SHA', repr(source.EVIDENCE_SHA))
    compile(text, 'historical_export007_worker.py', 'exec')
    notebook = copy.deepcopy(source.read(old.HERE / 'notebook.ipynb'))
    code = ''.join(notebook['cells'][0]['source'])
    tree = ast.parse(code)
    node = next(n for n in tree.body if isinstance(n, ast.Expr) and isinstance(n.value, ast.Call)
                and ast.unparse(n.value.func) == 'worker.write_bytes')
    lines = code.splitlines(True)
    lines[node.lineno-1:node.end_lineno] = ['worker.write_bytes(' + repr(text.encode()) + ')\n']
    notebook['cells'][0]['source'] = ''.join(lines).splitlines(True)
    notebook['cells'][0]['id'] = 'b1-historical-export007'
    return text, notebook


def prepare():
    proof = source.inspect(ARCHIVE, EVIDENCE, INPUTS)
    text, notebook = generated()
    destination = HERE / 'prepared'
    destination.mkdir(exist_ok=False)
    (destination / 'worker.py').write_bytes(text.encode())
    (destination / 'notebook.ipynb').write_text(json.dumps(notebook, indent=2), encoding='utf8')
    value = dict(status='PREPARED_NOT_PROVIDER_SUBMITTED', model=source.ITEM,
                 dataset_ref=DATASET + '/1', wall_seconds=1200, gpu=False, internet=False,
                 optimizer_updates=0, model_constructions=1, forward_calls=1, forward_anchors=2,
                 original_training_contract=source.TRAINING, expected_model_sha256=source.MODEL_SHA,
                 automatic_replay=False, new_export_not_recovered_archive=True,
                 notebook_sha256=source.sha(destination / 'notebook.ipynb'),
                 worker_sha256=source.sha(destination / 'worker.py'),
                 source_files={p.name: source.sha(p) for p in [HERE/'source.py', HERE/'bridge.py', Path(__file__)]},
                 input_files={'historical_checkpoint.tar': dict(path=str(ARCHIVE), sha256=source.ARCHIVE_SHA, bytes=ARCHIVE.stat().st_size),
                              'historical_evidence.tar': dict(path=str(EVIDENCE), sha256=source.EVIDENCE_SHA, bytes=EVIDENCE.stat().st_size)},
                 source_preflight=proof['status'])
    (destination / 'PREPARED.json').write_text(json.dumps(value, indent=2), encoding='utf8')
    return value


if __name__ == '__main__':
    print(json.dumps(prepare(), indent=2))
