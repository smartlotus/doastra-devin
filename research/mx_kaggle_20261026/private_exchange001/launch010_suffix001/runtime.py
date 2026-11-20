"""Isolated original native runner with a fresh suffix accounting adapter.

Called only by the existing admitted supervisor in its frozen source process.
No provider, credentials, resource allocation or old-run mutation here.
"""
import hashlib
import inspect
import json
from pathlib import Path
import types
from .accounting import ledger_factory, exclusive

NATIVE='research/act_time_mix_20261021/formal_v1/native.py'
PACKAGE='research.act_time_mix_20261021.formal_v1'
ORIGINAL_INPUTS_SHA='03c956197a6963ed7d03296fe00a7497e245e7c31248b7c18b56091ff508467a'
OLD="result=analyze(c,directory);result['native_charged_cumulative']=ledger.used\n        result['native_confirmed_cumulative']=ledger.confirmed"
NEW="result=analyze(c,directory);result['native_charged_new_suffix']=dict(ledger.used)\n        result['native_confirmed_new_suffix']=dict(ledger.confirmed)\n        result['derived_cumulative_accounting']=ledger.cumulative_evidence()"


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path):return json.loads(Path(path).read_bytes())


def transformed_source(source, expected_sha):
    if hashlib.sha256(source).hexdigest()!=expected_sha:
        raise ValueError('Archived native source identity differs')
    text=source.decode('utf8').replace('\r\n','\n')
    if text.count(OLD)!=1:raise ValueError('Original summary location differs')
    return text.replace(OLD,NEW,1)


def verify_prefix(directory, assessment):
    directory=Path(directory)
    expected={u+'.RESULT.json' for u in assessment['completed_units']}
    if {p.name for p in directory.glob('*.RESULT.json')}!=expected:
        raise ValueError('Exactly six accepted prefix results required')
    if (directory/'native_ledger').exists() or (directory/'FINAL.json').exists():
        raise ValueError('Fresh suffix state required, no old ledger restore')
    if list(directory.glob('*.OPENED.json')) or list(directory.glob('*.STORAGE_UNKNOWN.json')):
        raise ValueError('No invented OPENED records or unresolved successor attempts')
    for unit in assessment['completed_units']:
        for suffix in ('.RESULT.json','.npz'):
            name=unit+suffix
            refs=[v for k,v in assessment['input_sha256'].items() if k.endswith('/evaluation/'+name)]
            if len(refs)!=1 or sha(directory/name)!=refs[0]:
                raise ValueError('Original accepted prefix bytes differ')
        row=read(directory/(unit+'.RESULT.json'))
        if row['unit']['id']!=unit or row['trajectory_sha256']!=sha(directory/(unit+'.npz')):
            raise ValueError('Original prefix result/trajectory binding differs')


def load_runner(source_root, assessment, proposal):
    source_root=Path(source_root).resolve()
    for name,digest in assessment['archived_source_members'].items():
        if sha(source_root/name)!=digest:raise ValueError('Original source closure differs')
    path=source_root/NATIVE
    text=transformed_source(path.read_bytes(),assessment['archived_source_members'][NATIVE])
    module=types.ModuleType(PACKAGE+'._prospective_suffix010')
    module.__package__=PACKAGE;module.__file__=str(path)
    exec(compile(text,str(path), 'exec'),module.__dict__)
    # Relative imports must resolve inside the original frozen source tree.
    # In particular, current checkout inputs.py is known to differ from MX009.
    for value in (module.units,module.ready,module.Candidates,module.NativeBudget,module.batch_hash):
        actual=Path(inspect.getfile(value)).resolve()
        try:actual.relative_to(source_root)
        except ValueError:raise ValueError('Ambient dependency outside original source closure') from None
    if sha(inspect.getfile(module.ready))!=ORIGINAL_INPUTS_SHA:
        raise ValueError('Original archived inputs required; checkout revision is not equivalent')
    module.Ledger=ledger_factory(module.Ledger,assessment,proposal)
    return module


def execute(source_root, assessment, proposal, root, contract, directory, training,
            publish, storage, *, boundary):
    """Real original run, after root's frozen admission and renewable boundary.

    Existing process supervisor supplies the outer wall/STOP/ownership policy.
    A caller must not retry this entry after SUFFIX_EXECUTION_OPENED exists.
    """
    directory=Path(directory)
    if sha(contract)!=assessment['contract_sha256']:raise ValueError('Scientific contract changed')
    if (directory.parent/'STOP').exists():raise RuntimeError('STOP before suffix execution')
    identity=read(directory.parent/'IDENTITY.json')
    if identity!=dict(endpoint=proposal['endpoint'],contract_sha256=assessment['contract_sha256']):
        raise ValueError('Prospective endpoint identity differs')
    verify_prefix(directory,assessment)
    runner=load_runner(source_root,assessment,proposal)
    exclusive(directory/'SUFFIX_EXECUTION_OPENED.json',dict(endpoint=proposal['endpoint'],
        completed_units=assessment['completed_units'],new_units=proposal['units'],
        old_ledger_restored=False,automatic_replay=False))
    return runner.run(root,contract,directory,training,publish,storage,boundary=boundary)
