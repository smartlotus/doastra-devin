"""Read-only source/metadata analysis. Writes only this package's reports."""
from pathlib import Path
import email
import hashlib
import json
import zipfile

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / 'reports/b1_second_task_20261029/smol_runtime085'
BASE = ROOT / '.runtime/b2_byte_readback083/env/manifest.json'
WHEEL = ROOT / 'webhelp/old/doastraforgpt_round2_colab_20261020/doastraforgpt_round2_colab_20261020/05_colab_deployment/environment_payload/lerobot-0.4.4-1doastra565be0384b32-py3-none-any.whl'

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def read(p):
    return json.loads(Path(p).read_text(encoding='utf-8-sig'))

def write(n, value):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / n).write_text(json.dumps(value, indent=2) + '\n', encoding='utf-8')

def inventory(manifest):
    result = {}
    for a in manifest['assets']:
        if a['relative_path'].endswith('.whl'):
            name, version = Path(a['relative_path']).name.split('-')[:2]
            result[name.lower().replace('_', '-')] = dict(a, version=version)
    return result

def artifact(metadata, selector):
    rows = [x for x in metadata['urls'] if selector(x) and not x.get('yanked')]
    if len(rows) != 1:
        raise ValueError('Expected exactly one pinned artifact')
    x = rows[0]
    return dict(filename=x['filename'], bytes=x['size'], sha256=x['digests']['sha256'], url=x['url'])

def main():
    receipt = ROOT / 'reports/b2_kaggle_20261029/env_byte_readback083/RESULT.json'
    expected = next(x for x in read(receipt)['members'] if x['name'] == 'manifest.json')
    assert sha(BASE) == expected['sha256']
    manifest = read(BASE)
    inv = inventory(manifest)
    assert sha(WHEEL) == inv['lerobot']['sha256'], 'Frozen LeRobot wheel differs'
    comparison_path = ROOT / 'reports/b1_second_task_20261029/smol_runtime_contract083/REPORT.json'
    comparison = read(comparison_path)
    meta_dir = ROOT / 'reports/b1_second_task_20261028/smol_cpu047'
    paths = {n: meta_dir / ('metadata_' + n + '.json') for n in
             ['transformers_4.57.6', 'tokenizers_0.22.2', 'num2words_0.5.14', 'docopt_index']}
    metas = {n: read(p) for n, p in paths.items()}
    processor_source = ROOT / '.runtime/smol_install077/site/transformers/models/smolvlm/processing_smolvlm.py'
    processor_lines = processor_source.read_text(encoding='utf-8').splitlines()
    additions = [dict(name='transformers', version='4.57.6', **artifact(metas['transformers_4.57.6'], lambda x: x['filename'].endswith('-py3-none-any.whl'))),
                 dict(name='tokenizers', version='0.22.2', **artifact(metas['tokenizers_0.22.2'], lambda x: x['filename'] == 'tokenizers-0.22.2-cp39-abi3-manylinux_2_17_x86_64.manylinux2014_x86_64.whl'))]
    with zipfile.ZipFile(WHEEL) as z:
        raw = z.read('lerobot-0.4.4.dist-info/METADATA')
        requirements = email.message_from_bytes(raw).get_all('Requires-Dist')
        excerpts = {}
        for name in ['lerobot/policies/smolvla/modeling_smolvla.py', 'lerobot/policies/smolvla/processor_smolvla.py', 'lerobot/policies/smolvla/configuration_smolvla.py']:
            b = z.read(name)
            excerpts[name] = dict(sha256=hashlib.sha256(b).hexdigest(), lines=b.decode().splitlines()[:75])
    constraints = {'accelerate': '>=1.10.0,<2.0.0', 'datasets': '>=4.0.0,<5.0.0',
                   'einops': '>=0.8.0,<0.9.0', 'deepdiff': '>=7.0.1,<9.0.0',
                   'imageio': '>=2.34.0,<3.0.0', 'pyarrow': 'retain datasets4.8.5 closure; live metadata validation required',
                   'fsspec': 'retain datasets4.8.5 closure; do not inject datasets4.0.0 constraint',
                   'torchvision': '>=0.21.0,<0.26.0; exact +cu128 build retained'}
    rows = []
    for row in comparison['distribution_comparison']:
        if row['match']:
            continue
        name = row['distribution']
        rows.append(dict(row, decision='ADD_EXACT_LINUX_ARTIFACT' if not row['cloud_present'] else 'RETAIN_CLOUD_EXACT',
                         reason='Absent from cloud; required by selected Smol transformer path' if not row['cloud_present'] else constraints[name]))
    num = dict(name='num2words', version='0.5.14', **artifact(metas['num2words_0.5.14'], lambda x: x['filename'].endswith('.whl')))
    doc = metas['docopt_index']
    doc_candidates = [dict(filename=x['filename'], bytes=x['size'], sha256=x['digests']['sha256'], url=x['url']) for x in doc['releases'].get('0.6.2', [])]
    versions = {n: v['version'] for n, v in inv.items()}
    versions.update({x['name']: x['version'] for x in additions})
    contract = dict(schema='smol-runtime085-v1', stage='runtime_import_config_only',
                    frozen_environment_manifest_sha256=sha(BASE), expected_versions=versions,
                    overlay=additions, full_smol_extras_additional=[num],
                    full_smol_extras_blocker=dict(name='docopt', version='0.6.2', candidates=doc_candidates,
                        reason='No cloud distribution. Source artifact needs separately frozen wheel build/validation; no build admitted here.'),
                    budget=dict(wall_seconds=120, retries=0, optimizer_updates=0, native_steps=0,
                        model_constructions=0, forwards=0, download_bytes=0, install_bytes=0, output_bytes=1048576),
                    stop='Any mismatch/import failure/STOP/deadline: retain report and exit; no fallback pins or retries.',
                    admission='Fresh Root receipt bound to exact contract and probe SHA; named exclusive runtime, source bytes, storage/quota/release boundary required.',
                    model_load_qualified=False, training_qualified=False)
    write('CONTRACT.json', contract)
    write('DECISIONS.json', dict(ten_differences=rows, additions=additions,
        full_extras_gap=[num, contract['full_smol_extras_blocker']],
        caution='The 22-item Windows inventory is not the full Linux Smol extras closure. Never add its target directories to cloud PYTHONPATH.',
        rejected_downgrade='datasets4.0.0 would require dill<0.3.9,multiprocess<0.70.17,fsspec<=2025.3.0, conflicting with frozen cloud closure.'))
    write('SOURCE_EVIDENCE.json', dict(lerobot_requires_dist=requirements, wheel_members=excerpts,
        transformers_base_requires=metas['transformers_4.57.6']['info']['requires_dist'],
        num2words_requires=metas['num2words_0.5.14']['info']['requires_dist'],
        actual_smolvlm_processor=dict(path=str(processor_source.relative_to(ROOT)), sha256=sha(processor_source),
            import_lines=processor_lines[25:54], call_lines=processor_lines[165:180])))
    input_paths = [BASE, receipt, comparison_path, WHEEL, processor_source, *paths.values(),
        ROOT/'reports/b1_second_task_20261029/smol_install078/PROBE_COMBINED.json',
        ROOT/'reports/b1_second_task_20261029/smol_acquisition077/RESULT.json',
        ROOT/'reports/b1_second_task_20261029/smol_install077/RESULT.json',
        ROOT/'reports/b1_second_task_20261029/smol_install078/RESULT.json']
    write('INPUT_SHA256.json', [dict(path=str(p.relative_to(ROOT)), bytes=p.stat().st_size, sha256=sha(p)) for p in input_paths])
    print(json.dumps(dict(differences=len(rows), minimal_additions=len(additions), additional_full_extras=['num2words','docopt'], status='PREPARED_NOT_EXECUTED')))

if __name__ == '__main__':
    main()
