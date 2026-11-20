"""Read only exact reset encoders;never import a runtime or materialize a root."""
import ast
import copy
import hashlib
import json
from pathlib import Path


def require(value,message):
    if not value:raise ValueError(message)


def sha(body):return hashlib.sha256(body).hexdigest()


def extract_encoder(body):
    tree=ast.parse(body);functions=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='physical_reset_sha']
    require(len(functions)==1,'Unique original reset encoder required')
    function=copy.deepcopy(functions[0]);require(len(function.args.args)==1 and function.args.args[0].arg=='env'
        and not function.decorator_list and not function.args.defaults,'Unexpected reset encoder interface')
    if function.body and isinstance(function.body[0],ast.Expr) and isinstance(function.body[0].value,ast.Constant) and isinstance(function.body[0].value.value,str):
        function.body=function.body[1:]
    class Alias(ast.NodeTransformer):
        def visit_Name(self,node):
            if node.id=='sha256' and isinstance(node.ctx,ast.Load):
                return ast.copy_location(ast.Attribute(value=ast.Name(id='hashlib',ctx=ast.Load()),attr='sha256',ctx=ast.Load()),node)
            return node
    function=Alias().visit(function);ast.fix_missing_locations(function)
    require(not any(isinstance(n,(ast.Import,ast.ImportFrom,ast.Global,ast.Nonlocal,ast.With,ast.Try)) for n in ast.walk(function)),
        'Unexpected executable structure in reset encoder')
    return function


def frozen_B_encoder(notebook,expected_notebook,expected_module):
    body=Path(notebook).read_bytes()
    require(len(body)==expected_notebook['bytes'] and sha(body)==expected_notebook['sha256'],'Frozen B notebook identity differs')
    candidates=[]
    for cell in json.loads(body)['cells']:
        if cell['cell_type']!='code':continue
        for node in ast.walk(ast.parse(''.join(cell['source']))):
            if isinstance(node,ast.Dict) and any(isinstance(k,ast.Constant) and k.value=='qualification.py' for k in node.keys):
                value=ast.literal_eval(node)['qualification.py']
                if isinstance(value,str) and sha(value.encode())==expected_module:candidates.append(value.encode())
    require(len(candidates)==1,'Original pinned B qualification module absent/ambiguous')
    return candidates[0]


def compare(a,b):
    left,right=extract_encoder(a),extract_encoder(b)
    one,two=(ast.dump(n,include_attributes=False) for n in (left,right))
    require(one==two,'Frozen reset encoders differ after docstring and sha256-import normalization')
    return dict(status='FROZEN_A_B_RESET_ENCODING_AST_EQUIVALENT',canonical_AST_sha256=sha(one.encode()),
        source_A_sha256=sha(a),source_B_sha256=sha(b),normalization=['Remove function docstring only','Resolve fromhashlibimportsha256 tohashlib.sha256'],
        native_calls=0,model_loads=0,provider_calls=0,physical_state_values_compared=False,
        limitation='Encoding equivalence only;does not prove every declared digest was produced by this encoder or that two roots are physically fresh')


def canonical_encoder(body):
    """Compile only an already selected pure function,for isolated CPU fixtures.

    Callers must verify source bytes first. This is never runtime module import.
    """
    import numpy as np
    scope=dict(np=np,hashlib=hashlib)
    tree=ast.Module(body=[extract_encoder(body)],type_ignores=[]);ast.fix_missing_locations(tree)
    exec(compile(tree,'pinned_reset_encoder_function','exec'),scope)
    return scope['physical_reset_sha']


def run(task):
    task=Path(task).resolve();project=task.parents[1]
    source=project/'.runtime/ops_ab_b_bottleneck/reports/ab_b/B02b/native_calibration/FORMAL_FROZEN_002.json'
    frozen_body=source.read_bytes();frozen=json.loads(frozen_body)
    require(sha(frozen_body)=='7fd59cc3ad380cef6f5ccd9eb8464509936dcc72993d8c42a1950c021118ee68','Pinned shared reservation source differs')
    A=project/'.runtime/ab_a_native_env/research/ab_a/a03_mechanism_matrix.py';a=A.read_bytes()
    require(sha(a)==frozen['opened_registry']['closed_A03_reset_code']['sha256'],'Frozen A reset source differs')
    folder=project/'.runtime/ab_b_local_20261110/native_calibration_formal_002/shard_01';prep_path=folder/'SHARD_PREPARED.json'
    prep_body=prep_path.read_bytes();prep=json.loads(prep_body)
    require(prep['contract_id']==frozen['contract_id'] and prep['shard']==1,'Frozen B engineering source reference differs')
    notebook=folder/'notebook.ipynb';b=frozen_B_encoder(notebook,prep['notebook'],frozen['sources_sha256']['qualification.py'])
    comparison=compare(a,b)
    previous_path=task/'reports/ab_a_next/input_preparation/ROOT_EXCLUSION_UNION_002.json';previous=json.loads(previous_path.read_bytes())
    actual_A={r['root_id']:r for r in previous['a03_actual_identities']}
    for row in frozen['opened_registry']['closed_A03_roots']:
        require(all(actual_A[row['root_id']][key]==row[key] for key in ('root_id','reset_seed','physical_root_sha256')),'A03 accepted identity reference differs')
    # Follow exact identity-only selectors and accepted cloud archive pointers;
    # no model endpoint/outcome table is used in this exclusion decision.
    matrix_path=source.parent.parent/'FULL_MATRIX_001.json';matrix_body=matrix_path.read_bytes()
    matrix_pin=frozen['opened_registry']['original_complete_matrix']
    require(len(matrix_body)==matrix_pin['bytes'] and sha(matrix_body)==matrix_pin['sha256'],'Original B matrix metadata differs')
    matrix=json.loads(matrix_body);shards=matrix['matrix_shards']
    require(len(shards)==4,'Four original B accepted shards required')
    receipt_names=['FIRST_SEED_ACCEPTANCE_001.json','REMAINING_ENDPOINT_001_ACCEPTANCE.json','REMAINING_ENDPOINT_002_ACCEPTANCE.json','VISUAL_FINAL_ACCEPTANCE_001.json']
    archive_pointers=[];receipt_pins=[]
    for shard,name in zip(shards,receipt_names):
        path=matrix_path.parent/name;body=path.read_bytes();accepted=json.loads(body)
        require(shard['status']=='COMPLETE' and shard['pending'] is None
            and shard['physical_roots']==frozen['opened_registry']['original20physical_roots']
            and accepted['contract_id']==shard['source_contract_id'] and accepted['shard']==shard['shard']
            and accepted['provider_readback']==accepted['uploaded']['provider_readback']=='FULL_BYTE_SHA256_PASS'
            and accepted['uploaded']['file_id']==shard['drive_file_id']
            and all(accepted['uploaded'][k]==shard['archive'][k] for k in ('bytes','sha256')),
            'B physical identity/accepted archive metadata pointer differs')
        receipt_pins.append(dict(path=path.relative_to(project).as_posix(),bytes=len(body),sha256=sha(body)))
        archive_pointers.append(dict(contract_id=accepted['contract_id'],shard=accepted['shard'],uploaded=accepted['uploaded'],
            compute={k:accepted['compute'][k] for k in ('ref','kernel_id','version','source_sha256')}))
    independently_accepted_A=sorted({r['physical_root_sha256'] for r in actual_A.values()})
    declared_B=sorted(set(frozen['opened_registry']['original20physical_roots'].values())|{frozen['opened_registry']['engineering_root']})
    all_B=set(frozen['forbidden_reset_sha256']);known=set(independently_accepted_A)|set(declared_B)
    require(len(independently_accepted_A)==24 and len(declared_B)==21 and len(known)==45 and known<=all_B,'Frozen registry identity coverage differs')
    report=dict(schema='ab-a-next-reset-encoding-audit-v1',status=comparison['status'],comparison=comparison,
        source_pins=[dict(path=A.relative_to(project).as_posix(),bytes=len(a),sha256=sha(a)),
            dict(path=source.relative_to(project).as_posix(),bytes=len(frozen_body),sha256=sha(frozen_body)),
            dict(path=prep_path.relative_to(project).as_posix(),bytes=len(prep_body),sha256=sha(prep_body)),
            dict(path=notebook.relative_to(project).as_posix(),**prep['notebook']),
            dict(path=matrix_path.relative_to(project).as_posix(),bytes=len(matrix_body),sha256=sha(matrix_body)),*receipt_pins],
        exact_encoding_namespace='SO100_SORTED_NATIVE_RESET_VECTOR_V1',
        encoding_fields=['act','ctrl','mocap_pos','mocap_quat','qacc_warmstart','qpos','qvel','target_body_position','time','wrapper_step'],
        encoding='For each sortedfield:nameUTF8,dtypeStringUTF8,repr(shape)UTF8,contiguous C-order rawbytes;SHA256allfields',
        native_encoding_union=dict(independently_accepted_A03=independently_accepted_A,B_registry_declared_native=declared_B,
            union45=sorted(known),B_unattributed_remainder276=sorted(all_B-known)),
        evidence_roles=dict(A03_24='Accepted A identity metadata and unchanged frozen reset encoder',
            B20='All4accepted cloud archive metadata pointers and complete matrix identity map crosschecked;raw bytes not downloaded or reaudited here',
            engineering1='Frozen shared registry declaration;separate original raw identity link still unverified here',
            remaining276='Unattributed origin/encoding;retain original namespaces,do not claimnativequalifications'),
        B20_accepted_archive_identity_pointers=archive_pointers,
        prohibited_merges=['NPZ file digest is not a native reset-vector digest','321Bforbidden entries are not321independently proven native states',
            'Encoding equality does not establish root ancestry,physical independence or fresh candidate materialization'],
        preserved_UNKNOWN_ids=previous['preserved_UNKNOWN_ids'],new_A_roots_selected=False,inputs_pinned=False,allphysicalcomplete=False,
        outcomes_used_for_selection=False,native_calls=0,model_loads=0,provider_calls=0)
    return report,a,b
