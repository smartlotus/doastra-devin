"""Finite, immutable, stdlib-only diagnostic receipts. No exception messages."""
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import re

PHASES={'ADMISSION','UNPACK','BOOTSTRAP','OWNED_PIPELINE','PREPARATION','CONTINUATION',
        'POSTSETUP','STAGE','FREEZE','VALIDATE','SUPERVISE','PUBLICATION','PIPELINE_RESULT'}
MODES={'run','prepare','after_setup','stage_child','freeze_child','validate_child','supervise_child'}
STATIC=['LIVE_CONFIG.json','PIPELINE_RESULT.json','POSTSETUP.json','STAGE.json','ROOT_FIELDS.json',
        'preparation/CLOUD_PREPARATION_FINAL.json','preparation/PREPARED_INPUTS.json',
        'stage/STAGE_OPENED.json','stage/STAGE_FAILED.json','stage/SUPERVISOR_INPUTS.json',
        'freeze/FREEZE.json','publication/RESULT.json','private/access.json',
        'bundle/package/MX_DRIVE_TRANSPORT.py','bundle/package/MX_NAMESPACE.json',
        'preparation/package/research/mx_suffix010_continuation_20261027/job_supervisor.py']
CONTROLS=['owned_pipeline','stage_driver.control','freeze_driver.control','validate.control','supervise.control']
SUMMARY_KEYS={'status','returncode','group_closed','forced','stopped','timed_out','error_type',
              'reason','orphaned_at_command_exit','terminal_provider_commit','provider_release_verified'}
IDENTIFIER=re.compile(r'[A-Za-z_][A-Za-z_0-9.:-]{0,95}\Z')


def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    # Complete bytes first, exclusive hard-link publication; never overwrite.
    temporary=path.with_name(path.name+'.pending')
    with temporary.open('x',encoding='utf8') as stream:
        json.dump(value,stream,indent=2,allow_nan=False);stream.flush();os.fsync(stream.fileno())
    try:os.link(temporary,path)
    finally:temporary.unlink(missing_ok=True)


def read(path):return json.loads(Path(path).read_bytes())
def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda:stream.read(1<<20),b''):h.update(chunk)
    return h.hexdigest()
def scalar(value):
    if type(value) in (bool,int,type(None)):return value
    if isinstance(value,str) and IDENTIFIER.fullmatch(value) and not re.search(
            'token|secret|authorization|Bearer|ya29',value,re.I):return value
    return None


class Paths:
    """Only exact, predeclared files can become public relative paths."""
    def __init__(self,home,source):
        self.home=Path(home).absolute();self.source=Path(source).absolute();self.allowed={}
        for name in STATIC:self.add(self.home/name,'HOME/'+name)
        for name in ('vm_runner.py','diagnostics.py','adapter.py','offline_builder.py',
                     'legacy_owned.py','drive_transport_models_v2.py','SOURCE_MANIFEST.json',
                     'MX_SUFFIX010_PREPARATION.bin'):
            self.add(self.source/name,'SOURCE/'+name)
        for root in CONTROLS:
            for name in ('COMMAND.json','EXECUTED.json','GROUP_CLOSED.json','CHILD.log'):
                self.add(self.home/root/name,'HOME/'+root+'/'+name)
    def add(self,path,label):self.allowed[os.path.normcase(os.path.abspath(path))]=label
    def path(self,path):
        if path is None:return None
        try:return self.allowed.get(os.path.normcase(os.path.abspath(path)),'REDACTED_UNREGISTERED')
        except (TypeError,ValueError,OSError):return 'REDACTED_UNREGISTERED'


def error(exc,paths):
    frames=[];tb=exc.__traceback__
    while tb:
        label=paths.path(tb.tb_frame.f_code.co_filename)
        if label!='REDACTED_UNREGISTERED':
            frames.append(dict(path=label,line=tb.tb_lineno))
        tb=tb.tb_next
    return dict(error_class=scalar(type(exc).__name__) or 'REDACTED_CLASS',
                errno=exc.errno if isinstance(exc,OSError) and type(exc.errno) is int else None,
                path=paths.path(getattr(exc,'filename',None)),
                path2=paths.path(getattr(exc,'filename2',None)),frames=frames[-8:])


class Journal:
    def __init__(self,home,source,mode):
        if mode not in MODES:raise ValueError('Known mode required')
        self.paths=Paths(home,source);self.mode=mode;self.root=Path(home)/'diagnostics'/mode
        self.root.mkdir(parents=True,exist_ok=False);self.number=0;self.phase='ADMISSION'
    @contextmanager
    def step(self,phase,path=None):
        if phase not in PHASES:raise ValueError('Known phase required')
        if self.number>=16:raise ValueError('Diagnostic step ceiling reached')
        self.number+=1;self.phase=phase;folder=self.root/f'{self.number:02}_{phase}'
        common=dict(schema='mx.suffix013.phase001',mode=self.mode,phase=phase,
                    operation_path=self.paths.path(path),automatic_replay=False)
        write(folder/'ENTERED.json',dict(common,state='ENTERED'))
        result={}
        try:
            yield result
        except BaseException as exc:
            failure=dict(common,state='FAILED',**error(exc,self.paths))
            write(folder/'EXECUTED.json',dict(common,state='EXECUTED_WITH_ERROR'))
            write(folder/'EXIT.json',failure)
            primary=self.root/'PRIMARY.json'
            if not primary.exists():write(primary,failure)
            raise
        else:
            code=result.get('returncode')
            if code is not None and type(code) is not int:raise TypeError('Integer child returncode required')
            write(folder/'EXECUTED.json',dict(common,state='EXECUTED',returncode=code))
            write(folder/'EXIT.json',dict(common,state='SUCCEEDED' if code in (0,None) else 'COMMAND_FAILED',returncode=code))
    def primary(self):
        path=self.root/'PRIMARY.json';return read(path) if path.is_file() else None


def child_result(home,journal,returncode):
    """Never read success-only PIPELINE_RESULT after a failed continuation."""
    home=Path(home)
    if returncode!=0:
        failure=first_failure(home) or dict(error_class='ChildFailureWithoutReceipt',
                mode='after_setup',phase='CONTINUATION',path=None,errno=None)
        return dict(status='FAILED_PRIMARY_PRESERVED_NO_REPLAY',execution_status='UNKNOWN',
                    terminal_provider_commit=False,automatic_replay=False,
                    primary_failure=failure,continuation_returncode=returncode,
                    pipeline_result_present=(home/'PIPELINE_RESULT.json').is_file())
    with journal.step('PIPELINE_RESULT',home/'PIPELINE_RESULT.json'):
        return read(home/'PIPELINE_RESULT.json')


def log(path,tail):
    path=Path(path)
    if not path.is_file():return dict(state='MISSING',notices=[])
    notices=tail(path)
    return dict(state='PRESENT_NOTICES' if notices else 'PRESENT_FILTERED_EMPTY',
                bytes=path.stat().st_size,sha256=digest(path),notices=notices)


def first_failure(home):
    # A raw adapter child error precedes its parent's generic owned_run error.
    for mode in ('stage_child','freeze_child','validate_child','supervise_child','after_setup','prepare','run'):
        path=Path(home)/'diagnostics'/mode/'PRIMARY.json'
        if path.is_file():return read(path)
    return None


def collect(home,tail):
    home=Path(home);rows={}
    # Credential pathname is allowed in exceptions, but its body is never
    # opened or hashed by this diagnostic collector.
    names=[name for name in STATIC if not name.startswith('private/')]
    for root in CONTROLS:
        names.extend(root+'/'+n for n in ('EXECUTED.json','GROUP_CLOSED.json'))
    # Bootstrap currently has <=8 commands; bounded scan of first16 avoids glob traversal.
    for i in range(1,17):names.append('bootstrap/'+str(i)+'/EXIT.json')
    # Journal has three modes and a finite maximum16 sequential steps each.
    for mode in sorted(MODES):
        names.append('diagnostics/'+mode+'/PRIMARY.json')
        for i in range(1,17):
            for phase in sorted(PHASES):
                for name in ('ENTERED.json','EXECUTED.json','EXIT.json'):
                    candidate=f'diagnostics/{mode}/{i:02}_{phase}/{name}'
                    # Emit only actual diagnostic receipts; exact paths above
                    # still distinguish every science/control admission artifact.
                    if (home/candidate).is_file():names.append(candidate)
    for name in names:
        path=home/name
        if not path.is_file():rows[name]=dict(state='MISSING');continue
        row=dict(state='PRESENT',bytes=path.stat().st_size,sha256=digest(path))
        if path.suffix=='.json' and row['bytes']<=65536:
            try:
                value=read(path)
                if name.startswith('diagnostics/'):
                    # These are our own already-sanitized immutable receipts.
                    row['summary']=value
                elif isinstance(value,dict):
                    row['summary']={k:scalar(v) for k,v in value.items() if k in SUMMARY_KEYS}
            except (ValueError,UnicodeError):row['parse_status']='INVALID_JSON'
        rows[name]=row
    logs={root+'/CHILD.log':log(home/root/'CHILD.log',tail) for root in CONTROLS}
    return dict(schema='mx.suffix013.diagnostics-evidence001',receipts=rows,logs=logs,
                automatic_replay=False,raw_private_logs_exported=False,
                max_bootstrap_commands=16,max_steps_per_mode=16)


def main():
    """Original adapter invoked under a safe error boundary, same argv/workload."""
    import argparse
    import importlib.util
    import sys
    parser=argparse.ArgumentParser()
    entry=parser.add_mutually_exclusive_group(required=True)
    entry.add_argument('--adapter');entry.add_argument('--script')
    parser.add_argument('--sha256',required=True)
    parser.add_argument('--home',required=True);parser.add_argument('--source',required=True)
    parser.add_argument('--phase',choices=('STAGE','FREEZE','VALIDATE','SUPERVISE'),required=True)
    parser.add_argument('arguments',nargs=argparse.REMAINDER)
    args=parser.parse_args();mode=args.phase.lower()+'_child'
    journal=Journal(args.home,args.source,mode)
    try:
        path=args.adapter or args.script
        with journal.step(args.phase,path):
            if digest(path)!=args.sha256:raise ValueError('Pinned child entry differs')
            arguments=args.arguments[1:] if args.arguments[:1]==['--'] else args.arguments
            sys.argv=[path,*arguments]
            if args.adapter:
                spec=importlib.util.spec_from_file_location('mx013_original_adapter',path)
                adapter=importlib.util.module_from_spec(spec);spec.loader.exec_module(adapter)
                adapter.main()
            else:
                import runpy
                try:runpy.run_path(path,run_name='__main__')
                except SystemExit as exc:
                    if exc.code not in (0,None):raise
    except BaseException as exc:
        print(json.dumps(dict(error_type=scalar(type(exc).__name__) or 'REDACTED_CLASS')),flush=True)
        return 2
    return 0


if __name__=='__main__':raise SystemExit(main())
