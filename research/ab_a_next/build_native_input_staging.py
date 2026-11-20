"""Build a narrow derivative from frozen staging functions,not runtime patches."""
import ast
import hashlib
import base64
import json
import lzma

ORIGINAL_SHA='cff1ab8ea8ada84c52b1d2c191662a7e7433b7d0b86ef279a4454c9cabdf5e25'


def frozen_modules(notebook,spec):
    values=[]
    for cell in json.loads(notebook)['cells']:
        if cell['cell_type']!='code':continue
        for node in ast.walk(ast.parse(''.join(cell['source']))):
            if isinstance(node,ast.Assign) and any(isinstance(n,ast.Name) and n.id=='bundle' for n in node.targets):
                values.append(node.value.args[0].value)
    encoded,=values;bundle=base64.b64decode(encoded,validate=True)
    if len(bundle)!=spec['source_bundle']['bytes'] or hashlib.sha256(bundle).hexdigest()!=spec['source_bundle']['sha256']:raise ValueError('Frozen native source bundle differs')
    result={n:base64.b64decode(v,validate=True) for n,v in json.loads(lzma.decompress(bundle)).items()}
    if {n:hashlib.sha256(v).hexdigest() for n,v in result.items()}!=spec['modules']:raise ValueError('Frozen native module closure differs')
    return result


def build(original):
    if hashlib.sha256(original).hexdigest()!=ORIGINAL_SHA:raise ValueError('Exact original staging source required')
    text=original.decode();tree=ast.parse(text);names={'read','check','safe_name','stage_encoder','stage_inputs'}
    parts={n.name:ast.get_source_segment(text,n) for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names}
    if parts.keys()!=names:raise ValueError('Original staging function inventory differs')
    old='manifest = exact_file(inputs, "AB_A_FTE_MANIFEST.json", spec["heads_manifest"]["sha256"])'
    if parts['stage_inputs'].count(old)!=1:raise ValueError('Exact original singleton selector required')
    parts['stage_inputs']=parts['stage_inputs'].replace(old,'manifest = resolve_heads(spec, inputs, evidence)')
    preface='''"""New source-bound derivative of frozen A02 input staging;no policy imports."""
import hashlib,json,shutil,tarfile
from pathlib import Path,PurePosixPath
from native_manifest_resolver import resolve_bundle,ResolutionError

CAP=128*1024**2
HEADS={"features.json"}|{name for seed in (6101,6102) for name in (f"head_{seed}.safetensors",f"head_config_{seed}.json",f"action_stats_{seed}.json")}

def digest(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()

def exact_file(inputs,name,pin):
    matches=[p for p in Path(inputs).rglob(name) if p.is_file() and digest(p)==pin]
    if len(matches)!=1:raise ValueError('Expected one hash-bound '+name+'; found '+str(len(matches)))
    return matches[0]

def resolve_heads(spec,inputs,evidence):
    bound=spec['input_source_contexts']['heads'];ref=bound['ref'];owner,slug,version=ref.split('/')
    if bound['kind']!='dataset' or version!='1' or ref!='lotus30/doastra-ab-a-fte-heads-20261110-001/1':raise ValueError('Exact original heads dataset context required')
    inputs=Path(inputs).resolve()
    candidates=[inputs/'datasets'/owner/slug,inputs/slug]
    existing=[p for p in candidates if p.is_dir() and not p.is_symlink()]
    if len(existing)!=1:raise ValueError('One explicit dataset mount path required;actual candidates='+repr([str(p) for p in existing]))
    proof=dict(schema='ab-a-next-heads-mount-resolution-v1',frozen_source_ref=ref,provider_input_kind='dataset',
        mount_candidates=[str(p) for p in candidates],existing_mount=str(existing[0]),
        provider_version_binding='Exact dataset version in submitted immutable proposal;mount path itself carries no version',automatic_replay=False)
    try:
        resolved=resolve_bundle(contexts={ref:existing[0]},source_refs=[ref],manifest_name='AB_A_FTE_MANIFEST.json',
            manifest_pin=spec['heads_manifest'],members=spec['head_pins'],preferred_ref=ref)
        proof['resolution']=resolved.evidence
    except ResolutionError as error:
        proof['resolution']=error.evidence
        (Path(evidence)/'HEADS_SOURCE_RESOLUTION.json').write_text(json.dumps(proof,sort_keys=True,separators=(',',':'))+'\\n')
        raise
    (Path(evidence)/'HEADS_SOURCE_RESOLUTION.json').write_text(json.dumps(proof,sort_keys=True,separators=(',',':'))+'\\n')
    return resolved.manifest
'''
    result=(preface+'\n\n'+'\n\n'.join(parts[n] for n in ('read','check','safe_name','stage_encoder','stage_inputs'))+'\n').encode()
    compile(result,'native_input_staging.py','exec')
    return result
