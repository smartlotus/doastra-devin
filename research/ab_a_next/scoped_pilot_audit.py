"""Recompute native counts and terminal dispositions from frozen shard journals."""

import gzip
import hashlib
import io
import json
from pathlib import Path
import re
import tarfile


def require(condition,message):
    if not condition:
        raise ValueError(message)


def records(body):
    with gzip.GzipFile(fileobj=io.BytesIO(body)) as stream:
        raw=stream.read(16*1024**2+1)
    require(len(raw)<=16*1024**2, 'Native journal exceeds expanded bound')
    return [json.loads(line) for line in raw.splitlines()]


def check(read,spec,result,*,legacy_engineering=False):
    totals=dict(controls=0,physics_steps=0,resets=0,renders=0,restores=0,active_queries=0,
                shadow_queries=0,optimizer_updates=0,capture_controls=0,branch_controls=0)
    outcomes=[]
    expected={r['root_id']:r for r in spec['roots']}
    require(0<len(expected)<=4 and len(result['roots'])==len(expected)
            and {r['root_id'] for r in result['roots']}==set(expected),'Complete distinct-root evidence required')
    for root in result['roots']:
        plan=expected[root['root_id']]
        require([h['head'] for h in root['heads']]==plan['head_order'], 'Native head order differs')
        for head in root['heads']:
            h=head['head']; prefix=f"{root['root_id']}/head_{h}/"
            witness=json.loads(read(prefix+'ROOT_WITNESS.json'))
            require(witness['native_vector_sha256']==witness['expected']==plan['native_vector_sha256']
                    and witness['reset_seed']==plan['reset_seed'], 'Initial native witness differs')
            capture=records(read(prefix+f"capture_{root['root_id']}.jsonl.gz"))
            initials=[row for row in capture if row['kind']=='initial']
            steps=[row for row in capture if row['kind']=='control']
            queries=[row for row in capture if row['kind']=='query']
            require(len(initials)==1 and initials[0]['physical_root_sha256']==plan['native_vector_sha256']
                and [row['control'] for row in steps]==list(range(len(steps)))
                and all(row['plan']['queried_at']==row['plan']['available_at'] and len(row['plan']['actions'])==6
                        for row in queries), 'Parent journal sequence differs')
            totals['resets']+=1
            totals['renders']+=1+len(steps)
            totals['controls']+=len(steps)
            totals['capture_controls']+=len(steps)
            totals['active_queries']+=len(queries)
            status=head['cut_status']
            if status=='ELIGIBLE':
                require(len(steps)==plan['cut_control'] and not any(row['terminated'] for row in steps)
                    and [row['plan']['queried_at'] for row in queries]==[*range(0,plan['cut_control'],6),plan['cut_control']],
                    'Parent cut clock or eligibility differs')
            elif status=='CAPTURE_ORIGINAL_NATIVE_FULL_SUCCESS':
                require(bool(steps) and steps[-1]['terminated'] and len(steps)<=plan['cut_control'] and not head['branches'],
                    'Parent success disposition differs')
            elif status=='INVALID_INITIAL':
                require(initials[0]['initial_success'] is True and not steps and not queries and not head['branches'],
                    'Invalid initial disposition differs')
            elif status=='CAPTURE_SELECTED_ACTION_OUTSIDE_ENVELOPE':
                require(capture[-1]['kind']=='invalid_action' and not head['branches'], 'Parent action refusal missing')
            else:
                raise ValueError('Complete journal audit encountered unresolved parent')
            for branch in head['branches']:
                arm=branch['arm']
                slot=(f"engineering-{h}-t{plan['cut_control']:03d}" if legacy_engineering else
                      f"{root['root_id']}-h{h}-t{plan['cut_control']:03d}")
                journal=records(read(prefix+f'A2_BRANCH_{slot}_{arm}.jsonl.gz'))
                restore=[row for row in journal if row['kind']=='a2_restore']
                terminals=[row for row in journal if row['kind']=='terminal']
                require(len(restore)==len(terminals)==1 and terminals[0]==branch
                    and restore[0]['run_id']==spec['run_id'] and restore[0]['binding']==spec['binding']
                    and restore[0]['cut_id']==slot and restore[0]['arm']==arm
                    and branch['schedule_digest']==restore[0]['schedule_digest'] and branch['pending_budget_operation'] is None,
                    'Branch summary differs from its native journal')
                actual=[row for row in journal if row['kind']=='control']
                selected=[row for row in journal if row['kind']=='a2_selected_source']
                calls=[row for row in journal if row['kind']=='query']
                cut=plan['cut_control']; end=cut+len(actual)
                require(len(actual)==branch['committed_controls'] and [r['control'] for r in actual]==list(range(cut,end))
                    and branch['next_absolute_control']==end and end<=1000
                    and [r['plan']['queried_at'] for r in calls]==list(range(cut+6,end+(branch['status']=='ENVELOPE_REFUSAL'),6)),
                    'Native branch control or query clock differs')
                require(len(selected)==len(actual)+(branch['status']=='ENVELOPE_REFUSAL')
                    and all(s['control']==r['control'] for s,r in zip(selected,actual)), 'Selected action count differs')
                first_block=restore[0]['first_block']
                require([row['control'] for row in first_block]==list(range(cut,cut+6)), 'Initial commitment clock differs')
                for selected_row, control_row in zip(selected,actual):
                    if control_row['control']<cut+6:
                        planned=first_block[control_row['control']-cut]
                        require(selected_row['action']==planned['action']==control_row['action'],
                                'First commitment action differs from the frozen schedule')
                for row in actual:
                    require(all(re.fullmatch('[a-f0-9]{64}',row[field]) for field in ('observation_sha256','integration_sha256'))
                        and len(row['action'])==2, 'Physical control proof missing')
                if branch['status']=='SUCCESS':
                    require(bool(actual) and actual[-1]['terminated'] and not any(r['terminated'] for r in actual[:-1]),
                            'Native success flag differs')
                elif branch['status']=='TIMEOUT':
                    require(end==1000 and actual[-1]['truncated'] and not any(r['terminated'] for r in actual),
                            'Full native timeout differs')
                else:
                    refused=[r for r in journal if r['kind']=='invalid_action']
                    require(branch['status']=='ENVELOPE_REFUSAL' and len(refused)==1
                            and refused[0]['control']==end, 'Native envelope refusal missing')
                totals['controls']+=len(actual)
                totals['branch_controls']+=len(actual)
                totals['restores']+=1
                totals['renders']+=len(actual)+1
                totals['active_queries']+=len(calls)
                outcomes.append(dict(root_id=root['root_id'],head=h,arm=arm,status=branch['status']))
    totals['physics_steps']=50*totals['controls']
    require(totals==result['budget']['counts'] and result['budget']['pending'] is None,
            'Recomputed native ledger differs from the complete scientific budget')
    return dict(status='NATIVE_FULL_TASK_JOURNALS_RECOMPUTED',counts=totals,branch_outcomes=outcomes,
                physical_roots=len(expected),automatic_replay=False)


def verify_directory(directory,spec,result):
    return check(lambda name:(Path(directory)/name).read_bytes(),spec,result)


def verify_archive(stream,manifest,spec,result,*,strip_prefix='',legacy_engineering=False):
    indexed={r['name']:r for r in manifest}
    require(len(indexed)==len(manifest)<=384 and sum(r['bytes'] for r in manifest)<=64*1024**2,
            'Scientific archive exceeds audit memory bound')
    retained={}
    with tarfile.open(fileobj=stream,mode='r|gz') as archive:
        for item in archive:
            require(item.isfile() and item.name in indexed and item.name not in retained
                and '..' not in Path(item.name).parts and not Path(item.name).is_absolute()
                and item.size==indexed[item.name]['bytes'], 'Scientific process inventory differs')
            with archive.extractfile(item) as body:
                raw=body.read()
            require(hashlib.sha256(raw).hexdigest()==indexed[item.name]['sha256'], 'Scientific process member SHA differs')
            retained[item.name]=raw
    require(retained.keys()==indexed.keys(),'Scientific process members missing')
    return check(lambda name:retained[name.removeprefix(strip_prefix)],spec,result,
                 legacy_engineering=legacy_engineering)
