"""CPU-only integration of real cloud input staging;no environment/model setup."""
import hashlib
import json
from pathlib import Path
import tempfile
import time


def sha(body):return hashlib.sha256(body).hexdigest()


def run(work,pins,deadline):
    work=Path(work);spec=json.loads((work/'STAGING_SPEC.json').read_bytes())
    import native_input_staging as stage
    inputs=Path('/kaggle/input');teacher=spec['runtime']['teacher_manifest_sha256']
    manifest=stage.exact_file(inputs,'AB_A_INPUT_MANIFEST.json',teacher)
    if time.monotonic()>=deadline:raise TimeoutError('Input-staging deadline')
    with tempfile.TemporaryDirectory(prefix='real-input-stage-') as temporary:
        evidence=Path(temporary)
        try:processors,heads=stage.stage_inputs(spec,inputs,evidence,manifest)
        finally:
            proof=evidence/'HEADS_SOURCE_RESOLUTION.json'
            if proof.exists():(work/proof.name).write_bytes(proof.read_bytes())
        result=[]
        for role,directory,expected in [('processors',processors,spec['processor_pins']),('heads',heads,dict(spec['head_pins'],AB_A_FTE_MANIFEST=spec['heads_manifest']))]:
            for path in sorted(directory.iterdir()):
                if time.monotonic()>=deadline:raise TimeoutError('Input-staging deadline')
                body=path.read_bytes();key='AB_A_FTE_MANIFEST' if path.name=='AB_A_FTE_MANIFEST.json' else path.name
                if key not in expected or len(body)!=expected[key]['bytes'] or sha(body)!=expected[key]['sha256']:raise ValueError('Staged payload differs')
                result.append(dict(role=role,name=path.name,bytes=len(body),sha256=sha(body)))
        resolution=json.loads((evidence/'HEADS_SOURCE_RESOLUTION.json').read_bytes())
        (work/'HEADS_SOURCE_RESOLUTION.json').write_bytes((evidence/'HEADS_SOURCE_RESOLUTION.json').read_bytes())
    if len(result)!=14:raise ValueError('Six processor plus seven head members and manifest required')
    return dict(schema='ab-a-next-real-input-staging-cpu-v1',status='REAL_SOURCE_BOUND_INPUT_STAGING_PASS',
        original_staging_sha256=pins['original_staging_sha256'],derivative_sha256=pins['source_hashes']['native_input_staging.py'],
        staged_files=result,staged_file_count=14,heads_source_resolution=resolution,
        all_original_payload_pins_preserved=True,staged_payloads_temporary_cloud_only=True,
        no_environment_install=True,no_model_tensor_load=True,native_calls=0,model_loads=0,policy_queries=0,
        optimizer_updates=0,new_Y_labels=0,inputs_pinned=False,native_qualified=False,automatic_replay=False)
