"""Complete bounded source capsule; no credentials, weights, arrays or VM calls."""
from pathlib import Path
import json
import tarfile
from .entry import sha


ROOT=Path(__file__).resolve().parents[2]


def build(output):
    output=Path(output).resolve();output.relative_to((ROOT/'.runtime').resolve())
    if output.exists() or output.with_suffix('.tar').exists():
        raise FileExistsError('Immutable new capsule path required')
    files={}
    for directory in ('scripts/colab_cli_20261020/m2_v4',
                      'research/pusht_act_pool_20261021',
                      'research/mainline_input_ready_20261021'):
        for p in (ROOT/directory).rglob('*'):
            if p.is_file() and p.suffix in {'.py','.ps1','.bat'}:
                files[p.relative_to(ROOT).as_posix()]=p
    for relative in ('scripts/colab_cli_20261020/allocation_intent.py',
                     'scripts/colab_cli_20261020/cli.py',
                     'scripts/colab_cli_20261020/saved_timing_control.py',
                     'research/pusht_pool_a160_20261021_v1/common.py',
                     'research/pusht_round2_20261020_v1/export_dataset.py',
                     'research/pusht_round2_20261020_v1/support.py',
                     'research/pusht_round2_20261020_v1/admission_audit.py',
                     'research/matched_labeler/packet.py',
                     'research/standard_reset_labeler/rules.py',
                     'research/pusht_observation_m2_20261021/gate.py'):
        files[relative]=ROOT/relative
    public=('webhelp/doastraforgpt_round2_colab_20261020/'
            'doastraforgpt_round2_colab_20261020/05_colab_deployment/drive_transport_20261021/')
    for name in ('drive_transport.py','controller_access.py'):
        files[public+name]=ROOT/public/name
    inputs={'POOL_CONTRACT.json':'plans/pusht_pool_a160_20261021_v1/CONTRACT.json',
            'OLD_RESULT.json':'reports/pusht_pool_a160_20261021_v1/attempt002/RESULT.json',
            'OLD_RAW_ADMISSION.json':'reports/pusht_pool_a160_20261021_v1/attempt002/OLD_RAW_ADMISSION.json',
            'SAMPLE_COMMITTED.json':'.runtime/pusht_pool_a160_20261021_v1/package_revision003/metadata/old_receipts/root_2036103000.COMMITTED.json',
            'RECIPE_PROPOSAL.json':'plans/pusht_act_pool_20261021/RECIPE_PROPOSAL.json'}
    for name,relative in inputs.items():files['inputs/'+name]=ROOT/relative
    for name in ('INPUTS.json','T0.json','NAMESPACE.json','OBSERVATION_CONTRACT.json',
                 'HISTORY_PROVIDER_RECEIPT.json'):
        files['plans/pusht_m2_collect_v4_20261021/'+name]=ROOT/'plans/pusht_m2_collect_v3_20261021'/name
    files['inputs/HISTORY.json']=ROOT/'.runtime/pusht_m2_collect_v3_20261021/HISTORY.json'
    files['inputs/NATIVE_PARENT_CONTRACT.json']=ROOT/'.runtime/pusht_round2_20261020_v1/bundle/ROUND2_CONTRACT.json'
    m1='reports/pusht_pool_a160_20261021_v1/attempt002/m1_transport_v2/FINAL_ACCEPTANCE.json'
    files[m1]=ROOT/m1
    files['inputs/INPUT_READY_PROOFS.json']=ROOT/'reports/mainline_input_ready_20261021/INPUT_READY_PROOFS.json'
    if any(not p.is_file() for p in files.values()):
        raise FileNotFoundError('Declared startup dependency missing')
    if sum(p.stat().st_size for p in files.values())>2*1024**2:
        raise ValueError('Small source capsule cap2MiB')
    output.mkdir(parents=True);assets=[]
    for name,p in sorted(files.items()):
        dest=output/name;dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(p.read_bytes())
        assets.append(dict(path=name,bytes=dest.stat().st_size,sha256=sha(dest)))
    manifest=dict(schema='mainline.input-ready.capsule.v1',
        status='LOCAL_INPUT_READY_TOOLS_NOT_RESOURCE_AUTHORITY',assets=assets,
        scope=dict(VM=0,native=0,GPU=0),actual_training_data='NOT_ESTABLISHED',
        allocation_entry='scripts.colab_cli_20261020.m2_v4.m2_cli',
        persistent_launcher='scripts/colab_cli_20261020/m2_v4/Launch_M2.ps1',
        expected_missing_future_inputs=['New finite R0 scope/contract/public ticket/bootstrap access',
            'Resolved old unknown allocation','Actual48/48 data/export before training'])
    (output/'KIT_MANIFEST.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf8')
    archive=output.with_suffix('.tar')
    with tarfile.open(archive,'x') as tf:
        for p in sorted(output.rglob('*')):
            if p.is_file():tf.add(p,arcname=p.relative_to(output).as_posix(),recursive=False)
    return dict(archive=str(archive),bytes=archive.stat().st_size,sha256=sha(archive),
                members=len(assets)+1,source_assets=assets)
