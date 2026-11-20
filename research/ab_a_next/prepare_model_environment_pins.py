"""Prepare immutable cloud asset metadata without reading model/native bytes."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path


TASK=Path(__file__).resolve().parents[2]
PROJECT=TASK.parents[1]


def run():
    relative='.runtime/ab_a_cloud/ab_a_a04_pair_20261111_002/FREEZE.json'
    body=(PROJECT/relative).read_bytes();frozen=json.loads(body);spec=frozen['spec']
    unsigned={key:value for key,value in spec.items() if key!='binding'}
    digest=hashlib.sha256(json.dumps(unsigned,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
    if digest!=spec['binding'] or spec['binding']!='ad535940bd6c10a25af87bf4291f2705395d31038bac66d5f48ce779fc6bc637':
        raise ValueError('Existing immutable source scope differs')
    for head in (6101,6102):
        if spec['head_pins'][f'head_{head}.safetensors']['sha256']!=spec['source_hashes'][str(head)]:
            raise ValueError('Frozen head member/source mismatch')
    runtime=spec['runtime']
    selected_runtime={key:runtime[key] for key in ('native','native_paths','environment_manifest_sha256',
        'native_environment','native_packet','native_lock_source_sha256','mujoco_library_sha256')}
    value=dict(schema='ab-a-next-model-environment-pin-preparation-v1',status='HISTORICAL_ASSET_METADATA_PINNED',
        observed_utc=datetime.now(timezone.utc).isoformat(),source=dict(path=relative,bytes=len(body),sha256=hashlib.sha256(body).hexdigest(),binding=spec['binding']),
        policy_heads=spec['source_hashes'],head_pins=spec['head_pins'],processor_pins=spec['processor_pins'],
        heads_manifest=spec['heads_manifest'],input_archive=spec['input_archive'],runtime=selected_runtime,
        render_settings=spec['render_settings'],device=spec['device'],render_vendor=spec['render_vendor'],
        dataset_sources=frozen['dataset_sources'],kernel_sources=frozen['kernel_sources'],
        project_source_modules=spec['modules'],
        validation_scope='Immutable frozen metadata and hashes reconciled; not fresh provider index/bytes or new-protocol environment qualification',
        new_asset_downloads=0,model_loads=0,native_calls=0,teacher_required_for_new_fte_protocol=False,
        inputs_pinned=False,remaining=['Fresh physical root/ancestor exclusion manifest','New exact observation/cut/seed/order identities',
           'Exact frozen code and cloud source byte verification before a future run','New protocol native qualification and measured GPU budget'])
    output=TASK/'reports/ab_a_next/input_preparation/MODEL_ENV_PINS_001.json'
    output.parent.mkdir(parents=True,exist_ok=True)
    if output.exists():raise FileExistsError('Preserve existing metadata pin preparation')
    output.write_text(json.dumps(value,indent=2)+'\n',encoding='utf8')
    return dict(status=value['status'],head_count=2,new_model_bytes_downloaded=0,inputs_pinned=False,output_bytes=output.stat().st_size)


if __name__=='__main__':print(json.dumps(run()))
