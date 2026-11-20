"""Freeze a zero-science preservation job for four existing failed native runs."""
import hashlib
import json
from pathlib import Path

import operate_a02_native_runtime as runtime
from a02_cloud_native import digest, write_json

RUN_ID = 'ab_a_a02_evidence_20261111_001'
REF = 'lotus30/doastra-ab-a-evidence-20261111-001'
FOLDER = runtime.ROOT / RUN_ID
HEAD_MANIFEST = dict(bytes=2101, sha256='c3143fda7447ef94ed46b782a8ec0f17e8528c26bbaf346ec21283f5842c9f9a')


def input_spec():
    runs = []
    for suffix in range(8, 12):
        run_id = f'ab_a_a02_native_qualification_20261110_{suffix:03d}'
        folder = runtime.ROOT / run_id
        audit = runtime.read(folder / 'CONTROL_AUDIT.json')
        checkpoint = audit['compact_evidence'][run_id + '/CHECKPOINT.json']
        saved = runtime.read(folder / 'SAVE_RESPONSE.json')
        if (audit['run_id'] != run_id or audit['automatic_replay'] is not False
                or checkpoint['next_control'] != 16 or checkpoint['controls_before_stop'] != 16
                or saved['versionNumber'] != 1):
            raise ValueError('Legacy control identity differs')
        runs.append(dict(run_id=run_id, checkpoint=checkpoint, audit=audit,
                         kernel_id=saved['kernelId'], kernel_source=saved['ref'].removeprefix('/code/') + '/1'))
    manifest_path = runtime.ROOT / 'ab_a_fte_heads_20261110_001/input/AB_A_FTE_MANIFEST.json'
    if dict(bytes=manifest_path.stat().st_size, sha256=digest(manifest_path)) != HEAD_MANIFEST:
        raise ValueError('Frozen head manifest differs')
    manifest = runtime.read(manifest_path)
    durable = runtime.read(runtime.TASK / 'reports/ab_a/A02/DRIVE_ARCHIVE_NATIVE_002.json')
    return dict(run_id=RUN_ID, legacy_runs=runs, heads_manifest=HEAD_MANIFEST,
                head_pins=manifest['files'], durable_native_reference=durable,
                native_packet=dict(source='lotus30/doastra-smol-native-qual-input-20261101-028/1',
                    bytes=32409600, sha256='5cba33ae4118d741bd732335be5f6ea88a48045dc55852ef8c9928d3a774d863',
                    mount_sibling='native_inputs', disposition='RECONSTRUCTIBLE_PINNED_INPUTS'),
                active_seconds=300, native_controls=0, model_queries=0, optimizer_updates=0,
                scientific_calls=0, evidence_cap_bytes=128 * 1024**2, automatic_replay=False, a03_open=False)


def freeze():
    if FOLDER.exists():
        raise FileExistsError('Reconcile the existing evidence attempt')
    if any(p.exists() for p in (runtime.PROJECT / 'STOP', runtime.original.REPORT / 'STOP')):
        raise RuntimeError('STOP applies to evidence preservation')
    local = Path(__file__).parent
    names = ('a02_legacy_evidence.py', 'a02_interface_cloud.py', 'a02_cloud_runtime.py', 'a02_cloud_native.py')
    modules = {name: (local / name).read_bytes() for name in names}
    for name, body in modules.items():
        compile(body, name, 'exec')
    spec = input_spec()
    spec['modules'] = {name: hashlib.sha256(body).hexdigest() for name, body in modules.items()}
    spec['binding'] = hashlib.sha256(json.dumps(spec, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()
    code = ('from pathlib import Path\nimport sys,tempfile\n'
            "with tempfile.TemporaryDirectory(prefix='ab-a-evidence-src-') as folder:\n"
            '    root=Path(folder)\n'
            f'    modules={modules!r}\n'
            '    for name,body in modules.items():\n'
            '        (root/name).write_bytes(body)\n'
            '    sys.path.insert(0,folder)\n'
            '    from a02_legacy_evidence import cloud_job\n'
            f'    cloud_job({spec!r},root)\n')
    compile(code, REF, 'exec')
    notebook = dict(nbformat=4, nbformat_minor=5,
        metadata={'kernelspec': {'name': 'python3', 'language': 'python', 'display_name': 'Python 3'}},
        cells=[dict(cell_type='code', id='ab-a-legacy-evidence', source=code.splitlines(True),
                    metadata={}, execution_count=None, outputs=[])])
    FOLDER.mkdir()
    write_json(FOLDER / 'notebook.ipynb', notebook)
    value = dict(status='EVIDENCE_FROZEN_NOT_SUBMITTED', ref=REF, spec=spec,
        notebook=runtime.original.proof(FOLDER / 'notebook.ipynb'),
        dataset_sources=['lotus30/doastra-ab-a-fte-heads-20261110-001/1'],
        kernel_sources=[row['kernel_source'] for row in spec['legacy_runs']], enable_gpu=False,
        enable_internet=False, automatic_replay=False,
        authorization='USER_STANDING_EXPERIMENT_AUTHORIZATION_20261016')
    write_json(FOLDER / 'FREEZE.json', value)
    return value


if __name__ == '__main__':
    print(json.dumps(freeze(), indent=2))
