"""Read-only observation outcomes; transport failure never means worker failure."""
import io
import json


def valid_closed(final,ended,expected):
    if not isinstance(final,dict) or not isinstance(ended,dict):raise ValueError('Closed receipt must be a mapping')
    if any(final.get(k)!=v for k,v in expected.items()):raise ValueError('Closed receipt is not this full original attempt')
    child=ended['child']
    if not isinstance(child,dict) or not final.get('remote_boot_id') or child.get('boot_id')!=final['remote_boot_id']:
        raise ValueError('Closed receipt boot identity differs')
    if any(type(child.get(k)) is not int or child[k]<=0 for k in ('pid','start_ticks')):raise ValueError('Exact exited child identity missing')
    if type(ended.get('exit_code')) is not int or ended.get('stdout_closed') is not True:raise ValueError('Actual closed exit missing')
    if not isinstance(final.get('status'),str):raise ValueError('Final status missing')
    return True


def round_read(fetch,last_state=None,expected=None):
    result=dict(final=None,job_exit=None,state=last_state,unavailable=[],missing=[],action='CONTINUE_OR_RECONCILE')
    for name,key in [('FINAL.json','final'),('JOB_EXIT.json','job_exit'),('STATE.json','state')]:
        try:result[key]=fetch(name)
        except FileNotFoundError:result['missing'].append(name)
        except Exception as error:result['unavailable'].append(dict(name=name,error_type=type(error).__name__))
    if result['final'] is not None and result['job_exit'] is not None:
        try:
            if expected is None:raise ValueError('Expected full attempt binding required')
            valid_closed(result['final'],result['job_exit'],expected)
            result['action']='CLOSED_RESULT_AVAILABLE'
        except Exception as error:
            result['unavailable'].append(dict(name='CLOSED_RECEIPT_IDENTITY',error_type=type(error).__name__))
    elif result['job_exit'] is not None:result['action']='CLOSED_WORKER_WITHOUT_RESULT_RECONCILE'
    # There is deliberately no STOP/unassign/new/replay operation in this module.
    return result


def provider_delivery(api,namespace,notebook_uuid,endpoint,work_unit_id):
    """Known tiny final generation, not a Drive-wide scan or weight download."""
    generation='b1-student-'+notebook_uuid[:8]+'-final'
    q="'"+namespace+"' in parents and trashed=false and name contains '"+generation+"-'"
    response=api.request('GET','https://www.googleapis.com/drive/v3/files',params={
        'q':q,'fields':'files(id,name,size,appProperties,parents),nextPageToken','pageSize':10})
    try:found=response.json()
    finally:response.close()
    items=[m for m in found.get('files',[]) if m.get('name','').startswith(generation+'-') and m.get('appProperties',{}).get('doastra_line')=='b1']
    if found.get('nextPageToken') or len(items)>1:raise ValueError('Ambiguous immutable delivery; never choose a preferred result')
    if not items:return None
    meta=items[0];checksum=meta['appProperties']['sha256'];size=int(meta['size'])
    if not 0<size<=128*1024 or not meta['name'].endswith('-'+checksum):raise ValueError('Tiny delivery identity/size differs')
    data=io.BytesIO();count=api.verify_bytes(meta['id'],checksum,size,data)
    if count!=size:raise ValueError('Provider delivery bytes differ')
    value=json.loads(data.getvalue())
    if (value['notebook_uuid'],value['endpoint'],value['work_unit_id'])!=(notebook_uuid,endpoint,work_unit_id):raise ValueError('Delivery is not the original exact attempt')
    valid_closed(value['final'],value['job_exit'],dict(notebook_uuid=notebook_uuid,endpoint=endpoint,work_unit_id=work_unit_id))
    if value['job_exit']['child']['boot_id']!=value['remote_boot_id']:raise ValueError('Closed job boot binding differs')
    return dict(final=value['final'],job_exit=value['job_exit'],delivery_ref=dict(file_id=meta['id'],bytes=size,sha256=checksum,
        tier='INDEPENDENT_PROVIDER_FULL_BYTE_SHA256_DELIVERY_READBACK'))
