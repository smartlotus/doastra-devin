"""Existing Contents/runtime interfaces for eval dispatch and bounded return audit."""
from pathlib import Path
import time
from .ledger import read,durable_new
from .models import sha
from .small_bundle import LIMIT,materialize
from .closeout import audit,closed_exit


def dispatch(runtime,remote,context,run,private):
    run=Path(run);private=Path(private)
    durable_new(run/'COMPUTE_DISPATCH_INTENT.json',dict(context=context,evaluation_episodes=384,
        formal_optimizer_updates=0,replay_allowed=False))
    code=('import subprocess,sys,os\nfrom pathlib import Path\nb=Path('+repr(remote)+');'
          'log=(b/"outer_stdout.log").open("xb");'
          'p=subprocess.Popen([sys.executable,"-B","-m","research.pusht_formal_eval_20261024.outer_launcher",'
          '"--base",str(b)],cwd=b,env=dict(os.environ,PYTHONPATH=str(b),PYTHONDONTWRITEBYTECODE="1"),'
          'stdout=log,stderr=subprocess.STDOUT,start_new_session=True);print(p.pid)')
    try:
        result=runtime.execute_code(code,timeout=60)
        durable_new(private/'DISPATCH_OUTPUTS.json',dict(outputs=result))
        if any(v.get('output_type')=='error' for v in result):raise RuntimeError('Remote dispatch returned error')
    except Exception as error:
        durable_new(run/'DISPATCH_RETURN_UNKNOWN.json',dict(error_type=type(error).__name__,reexec=False))
        # Observe the same remote directory; never issue the dispatch again.


def collect(client,remote,context,run,private,contract,decision):
    run=Path(run);private=Path(private)
    outer=read(run/'OUTER_CHILD.json');ended=read(run/'OUTER_EXIT.json')
    if outer.get('context')!=context or ended.get('context')!=context:
        raise ValueError('Original outer context differs')
    closed_exit(ended,outer['child'])
    parts=private/'RETURN_PARTS';parts.mkdir(exist_ok=False)
    client.download(remote+'/return_packet/RETURN_MANIFEST.json',str(parts/'RETURN_MANIFEST.json'))
    manifest=read(parts/'RETURN_MANIFEST.json')
    if manifest.get('context')!=context or not 0<len(manifest['parts'])<=512:
        raise ValueError('Original bounded eval return required')
    for index,part in enumerate(manifest['parts']):
        name='return_'+str(index).zfill(4)+'.bin'
        if part['name']!=name or not 0<part['bytes']<=LIMIT:raise ValueError('Original return chunk differs')
        client.download(remote+'/return_packet/'+name,str(parts/name))
    target=run/'RETURNED';receipt=materialize(parts,target,context)
    final=read(target/'FINAL.json')
    result=audit(target,contract,decision,context,final['worker'],final['launcher'])
    (run/'RETURN_BUNDLE_MANIFEST.json').write_bytes((parts/'RETURN_MANIFEST.json').read_bytes())
    durable_new(run/'RETURN_BUNDLE_READBACK.json',receipt)
    durable_new(run/'SAFE_TO_RELEASE.json',dict(context=context,audit=result,
        outer_child_sha256=sha(run/'OUTER_CHILD.json'),outer_exit_sha256=sha(run/'OUTER_EXIT.json'),
        return_manifest_sha256=sha(run/'RETURN_BUNDLE_MANIFEST.json'),final_sha256=sha(target/'FINAL.json')))
    return result


def observe(client,exchange,remote,context,run,private,wait):
    run=Path(run);private=Path(private);sequence=0
    while True:
        sequence+=1;seen={};errors=[]
        try:exchange.tick()
        except Exception as error:errors.append(dict(operation='ACCESS_EXCHANGE',error_type=type(error).__name__))
        for name in ('OUTER_CHILD.json','OUTER_EXIT.json','OUTER_NOT_DISPATCHED.json','RETURN_READY.json','RETURN_ERROR.json','BOOTSTRAP_ERROR.json'):
            try:
                path=private/('OBS_'+str(sequence)+'_'+name);client.download(remote+'/'+name,str(path));seen[name]=read(path)
            except Exception as error:errors.append(dict(operation=name,error_type=type(error).__name__))
        durable_new(run/('OBSERVATION_'+str(sequence)+'.json'),dict(files=seen,errors=errors,epoch=time.time(),cloud_failure_inferred=False))
        if 'OUTER_NOT_DISPATCHED.json' in seen:
            value=seen['OUTER_NOT_DISPATCHED.json']
            if value.get('context')!=context or value.get('child_created') is not False:
                raise ValueError('Original no-child evidence differs')
            durable_new(run/'OUTER_NOT_DISPATCHED.json',value)
            raise RuntimeError('Bootstrap child was not dispatched; retain allocation for exact closeout')
        for name in ('OUTER_CHILD.json','OUTER_EXIT.json'):
            if name in seen:
                if seen[name].get('context')!=context:raise ValueError('Original outer process context differs')
                path=run/name
                if path.exists():
                    if read(path)!=seen[name]:raise ValueError('Original process evidence changed')
                else:durable_new(path,seen[name])
        if 'OUTER_EXIT.json' in seen:
            if 'OUTER_CHILD.json' not in seen:raise ValueError('Missing original child identity')
            closed_exit(seen['OUTER_EXIT.json'],seen['OUTER_CHILD.json']['child'])
            if 'RETURN_READY.json' not in seen:raise RuntimeError('Closed bootstrap/launcher without return; preserve VM evidence')
            if seen['RETURN_READY.json'].get('context')!=context:raise ValueError('Original return context differs')
            return
        if ((run/'STOP').exists() or (run/'guard/GUARD_STOP_REQUEST.json').exists()) and not (run/'STOP_UPLOADED.json').exists():
            stop=private/'STOP';stop.touch(exist_ok=True)
            client.upload(str(stop),remote+'/STOP');durable_new(run/'STOP_UPLOADED.json',dict(epoch=time.time()))
        wait(15)
