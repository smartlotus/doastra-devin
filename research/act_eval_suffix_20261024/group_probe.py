"""Positive original boot/group observation after a recorded bootstrap failure."""
from pathlib import Path
import time
from research.pusht_formal_eval_20261024.ledger import read,durable_new,file_sha
from .failure_closeout import audit

MARKER='ACT_SUFFIX_ORIGINAL_BOOT_GROUP_EMPTY'
FILES=('OUTER_CHILD.json','OUTER_EXIT.json','BOOTSTRAP_ERROR.json','FAILURE_GROUP_PROBE.json')


def command(child):
    pid=child['pid']
    if type(pid) is not int or pid<=0:raise ValueError('Exact child PID required')
    return ('import os\nfrom pathlib import Path\n'
        'assert Path("/proc/sys/kernel/random/boot_id").read_text().strip()=='+repr(child['boot_id'])+'\n'
        'members=[]\n'
        'for entry in Path("/proc").iterdir():\n'
        ' if entry.name.isdigit():\n'
        '  try:\n'
        '   if os.getpgid(int(entry.name))=='+str(pid)+': members.append(int(entry.name))\n'
        '  except ProcessLookupError: pass\n'
        'assert not members\nprint('+repr(MARKER)+')')


def confirm_failure(runtime,context,run,private):
    """Caller must freshly GET the exact original UUID before this probe."""
    run=Path(run);private=Path(private)
    outer=read(run/'OUTER_CHILD.json');ended=read(run/'OUTER_EXIT.json');error=read(run/'BOOTSTRAP_ERROR.json')
    child=outer['child']
    probe=dict(context=context,child=child,boot_id=child['boot_id'],group_empty=True,
        same_uuid_get_confirmed=True,observed_epoch=time.time())
    # Validate the failure identity before any kernel execution.
    audit(context,outer,ended,error,probe)
    outputs=runtime.execute_code(command(child),timeout=60)
    durable_new(private/'FAILURE_GROUP_OUTPUTS.json',dict(outputs=outputs))
    lines=[line.strip() for value in outputs for line in value.get('text','').splitlines()]
    if any(v.get('output_type')=='error' for v in outputs) or MARKER not in lines:
        raise ValueError('Positive original process-group closure not observed')
    probe['observed_epoch']=time.time()
    durable_new(run/'FAILURE_GROUP_PROBE.json',probe)
    result=audit(context,outer,ended,error,probe)
    durable_new(run/'FAILED_BOOTSTRAP_SAFE.json',dict(context=context,audit=result,
        files={name:file_sha(run/name) for name in FILES}))


def recheck_failure(run,b):
    run=Path(run);proof=read(run/'FAILED_BOOTSTRAP_SAFE.json');context=proof['context']
    owned=read(run/'BINDING.json');intent=read(run/'COMPUTE_DISPATCH_INTENT.json')
    if (context!=intent['context'] or context.get('task_id')!=b['scope']
            or context.get('source_packet_sha256')!=b['source_packet_sha256']
            or any(context.get(k)!=owned[k] for k in ('endpoint','notebook_uuid'))):
        raise ValueError('Failure proof original assignment differs')
    if proof['files']!={name:file_sha(run/name) for name in FILES}:
        raise ValueError('Failure closeout evidence changed')
    probe=read(run/'FAILURE_GROUP_PROBE.json')
    if not 0<=time.time()-probe['observed_epoch']<=120:
        raise ValueError('Fresh process-group probe required')
    result=audit(context,read(run/'OUTER_CHILD.json'),read(run/'OUTER_EXIT.json'),
        read(run/'BOOTSTRAP_ERROR.json'),probe)
    if result!=proof['audit']:raise ValueError('Failure closeout audit changed')
    return True
