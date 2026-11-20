"""New continuation entry on the original Smol/Windows host lifecycle."""
import argparse
import ast
import importlib.util
import json
from pathlib import Path
import re
import sys
import time
import bootstrap

ROOT=bootstrap.ROOT
HERE=Path(__file__).resolve().parent
ORIGINAL=ROOT/'reports/smolvla_base250_20261023_readback_fix'


def rewrite_execute(source):
    """Bounded source adaptation; preserve original renewal/observe/finally body."""
    tree=ast.parse(source)
    node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='execute')
    lines=source.splitlines(keepends=True)
    code=''.join(lines[node.lineno-1:node.end_lineno])
    old="base = '/content/smol_min_' + owned['notebook_uuid'].replace('-', '')"
    if code.count(old)!=1: raise ValueError('Original base interface changed')
    code=code.replace(old,"base = '/content/' + b['continuation_operation']")
    start=code.index("        call('from pathlib import Path\\nimport os\\nb=Path('")
    end=code.index("        expiry = read(b['access_path'])",start)
    code=code[:start]+'''        def continuation_upload(source, target):
            name = Path(target).name
            return upload_and_verify(client, source, target, private/('READBACK038_'+name),
                sha=sha, is_timeout=observation_timeout,
                record=lambda attempt,value: write(private/('TRANSFER038_'+name+'_'+str(attempt)+'.json'),value))
        prepared = bootstrap.prepare(operation=b['continuation_operation'], private=private,
                                     call=call, upload=continuation_upload)
        if prepared['base'] != base: raise ValueError('Continuation base mismatch')
'''+code[end:]
    old="try: call(code, 'TRAINING_DISPATCH')"
    if code.count(old)!=1: raise ValueError('Original dispatch interface changed')
    code=code.replace(old,"try: bootstrap.dispatch(prepared, private=private, call=call)")
    # Dead original fresh-run launch text must not remain as a misleading fallback.
    start=code.index("        code = ('import subprocess,sys\\nfrom pathlib import Path\\nb=Path('")
    end=code.index("        write(run / 'COMPUTE_DISPATCH_INTENT.json'",start)
    code=code[:start]+code[end:]
    compile(code,'continuation_execute038','exec')
    return code


def load_parent():
    sys.path.insert(0,str(ORIGINAL))
    spec=importlib.util.spec_from_file_location('smol_original_controller038',ORIGINAL/'adapter.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


def validate_public(b):
    if not re.fullmatch(r'[a-z][a-z0-9_]{5,63}',b['continuation_operation']):
        raise ValueError('Explicit new operation required')
    old=json.loads((ORIGINAL/'HOST_BINDING.json').read_bytes())
    if b['owner_thread']==old['owner_thread'] or b['scientific_task_id']==old['scientific_task_id'] or b['alias']==old['alias']:
        raise ValueError('New owner, task and alias required')
    if b['control_revision']!='CONTINUATION038_ORIGINAL_SCIENCE' or b['continuation_packet_sha256']!=bootstrap.PACKET_SHA:
        raise ValueError('Continuation revision differs')
    for key in ('run_dir','private_dir','access_path','sdk_credential_path'):
        p=Path(b[key]).resolve();p.relative_to(ROOT.resolve())
        if p==Path(old[key]).resolve(): raise ValueError('Closed run/private identity reuse')
    # Retain all inherited scientific and lifecycle pins; never silently re-pin drift.
    if any(b['source_sha256'].get(k)!=v for k,v in old['source_sha256'].items()):
        raise ValueError('Inherited frozen dependency pins changed')
    for p in (HERE/'controller.py',HERE/'bootstrap.py',ROOT/'research/smolvla_kaggle_20261026/packet.py',
              ROOT/'research/smolvla_kaggle_20261026/resume_20261028/continuation_remote.py',
              ROOT/'research/smolvla_kaggle_20261026/resume_20261028/restore_original_inputs.py'):
        if b['source_sha256'].get(p.relative_to(ROOT).as_posix())!=bootstrap.sha(p):
            raise ValueError('Continuation controller source unbound: '+p.name)
    for key in ('scientific_source','scientific_contract_sha256','scope','sdk_request','qualification_only'):
        if b[key]!=old[key]: raise ValueError('Original science/hardware scope changed: '+key)


def plan(binding):
    b=json.loads(Path(binding).read_bytes());validate_public(b)
    for name,digest in b['source_sha256'].items():
        source=(ROOT/name).resolve();source.relative_to(ROOT.resolve())
        if bootstrap.sha(source)!=digest:raise ValueError('Bound source drift before controller import: '+name)
    parent=load_parent()
    # Scoped module instance only: original files and closed identities are immutable.
    parent.OWNER=b['owner_thread'];parent.TASK=b['scientific_task_id']
    original_validate=parent.validate
    def validate(path,ticket_path=None,root=ROOT,require_access=True):
        actual=json.loads(Path(path).read_bytes());validate_public(actual)
        if actual['owner_thread']!=b['owner_thread'] or actual['scientific_task_id']!=b['scientific_task_id']:
            raise ValueError('Bound owner changed')
        return original_validate(path,ticket_path,root,require_access)
    parent.validate=validate;parent.bootstrap=bootstrap
    exec(rewrite_execute((ORIGINAL/'adapter.py').read_text('utf-8')),parent.__dict__)
    class Plan(parent.Plan):
        pass
    Plan.validate=staticmethod(validate);Plan.execute=staticmethod(parent.execute)
    return Plan(),parent


def freeze(args):
    """Root-only local freeze; no provider call, no synthetic admission ticket."""
    old=json.loads((ORIGINAL/'HOST_BINDING.json').read_bytes())
    for name,digest in old['source_sha256'].items():
        if bootstrap.sha(ROOT/name)!=digest: raise ValueError('Inherited source drift: '+name)
    proof=json.loads(Path(args.sdk_proof).read_bytes())
    if (proof.get('status')!='EXACT_SNAPSHOT_FACTORY_GET_PASS' or proof.get('cold_refresh_attempts')!=0
            or proof.get('snapshot_sha256')!=bootstrap.sha(args.sdk)
            or proof.get('transport_sha256')!=bootstrap.sha(ORIGINAL/'transport_v3.py')
            or proof['actual_expiry_epoch']<time.time()+2700):
        raise ValueError('Fresh actual SDK proof required')
    b=dict(old,owner_thread=args.owner,scientific_task_id=args.task,alias=args.operation,
           continuation_operation=args.operation,control_revision='CONTINUATION038_ORIGINAL_SCIENCE',
           continuation_packet_sha256=bootstrap.PACKET_SHA,run_dir=str(Path(args.run).resolve()),
           private_dir=str(Path(args.private).resolve()),access_path=str(Path(args.access).resolve()),
           sdk_credential_path=str(Path(args.sdk).resolve()),sdk_initial_sha256=proof['snapshot_sha256'],
           sdk_initial_expiry_epoch=proof['actual_expiry_epoch'],sdk_snapshot_qualification_sha256=bootstrap.sha(args.sdk_proof))
    files=dict(old['source_sha256'])
    for p in [HERE/'bootstrap.py',HERE/'controller.py',ROOT/'research/smolvla_kaggle_20261026/packet.py',
              *sorted((ROOT/'research/smolvla_kaggle_20261026/resume_20261028').glob('*.py'))]:
        files[p.relative_to(ROOT).as_posix()]=bootstrap.sha(p)
    b['source_sha256']=files;validate_public(b)
    if Path(b['run_dir']).exists():raise FileExistsError('Fresh operation run required')
    with Path(args.binding).open('x') as out:json.dump(b,out,indent=2)
    p,_=plan(args.binding);p.validate(args.binding,require_access=False)
    print(json.dumps(dict(binding=args.binding,sha256=bootstrap.sha(args.binding),admission='L4_TICKET_REQUIRED',provider_calls=0)))


def launch(binding,ticket):
    p,parent=plan(binding);b,_,_=p.validate(binding,ticket)
    if Path(b['run_dir']).exists():raise FileExistsError('Fresh run required; use original closeout for ambiguous previous attempts')
    module=ROOT/'scripts/colab_maintenance_20261021/runtime/windows_guard_v1.py'
    argv=[sys.executable,'-B',str(HERE/'controller.py'),'run','--binding',str(Path(binding).resolve()),'--ticket',str(Path(ticket).resolve())]
    spec=dict(run=b['run_dir'],controller_command=argv,closeout_command=argv+['--closeout'],cwd=str(ROOT),
              credential_path=b['access_path'],stop_path=str(Path(b['run_dir'])/'STOP'),
              safety_reserve_seconds=900,stop_grace_seconds=600,closeout_timeout_seconds=120)
    target=Path(binding).with_name('GUARD_SPEC038.json')
    parent.write(target,spec)
    return parent.load_module(module,'smol_continuation_guard038').launch(target)


def main():
    parser=argparse.ArgumentParser(description=__doc__);sub=parser.add_subparsers(dest='command',required=True)
    f=sub.add_parser('freeze')
    for name in ('binding','owner','task','operation','run','private','access','sdk','sdk-proof'):f.add_argument('--'+name,required=True)
    for command in ('launch','run','check'):
        p=sub.add_parser(command);p.add_argument('--binding',required=True)
        if command!='check':p.add_argument('--ticket',required=True)
        if command=='run':p.add_argument('--closeout',action='store_true')
    args=parser.parse_args()
    if args.command=='freeze':freeze(args)
    elif args.command=='launch':print(json.dumps(launch(args.binding,args.ticket)))
    else:
        p,parent=plan(args.binding)
        if args.command=='check':p.validate(args.binding,require_access=False);print('PUBLIC_BINDING_VALID_NO_RESOURCE_ADMISSION')
        else:
            from host_runner import run
            raise SystemExit(run(p,args.binding,args.ticket,only_closeout=args.closeout))


if __name__=='__main__':main()
