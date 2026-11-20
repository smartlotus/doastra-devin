"""The scientific acceptance rejects premature timeouts and incomplete native proof."""

import copy
import gzip
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'research/ab_a_next'))
from scoped_pilot_audit import check


class NativeAuditTests(unittest.TestCase):
    def fixture(self,branch_status='SUCCESS',end=2):
        root='fixture-root'; sha='a'*64; arms=['COMPLETE_OLD_TAIL','COMPLETE_NEW_PREFIX','NEW_FIRST_ACTION_ONLY']
        plan=dict(root_id=root,reset_seed=123,native_vector_sha256=sha,cut_control=1,head_order=[6101,6102])
        spec=dict(run_id='fixture',binding='b'*64,roots=[plan])
        bodies={}; result=dict(roots=[dict(root_id=root,heads=[])],budget=dict(counts={},pending=None))
        counts=dict(controls=0,physics_steps=0,resets=0,renders=0,restores=0,active_queries=0,
                    shadow_queries=0,optimizer_updates=0,capture_controls=0,branch_controls=0)
        def store(name,value,journal=False):
            raw=(b'\n'.join(json.dumps(r).encode() for r in value) if journal else json.dumps(value).encode())
            bodies[name]=gzip.compress(raw) if journal else raw
        def control(c,terminal=False):
            return dict(kind='control',control=c,action=[.2,.1],terminated=terminal,
                        truncated=c==999,observation_sha256=sha,integration_sha256=sha)
        def query(c):
            return dict(kind='query',plan=dict(queried_at=c,available_at=c,actions=[[.2,.1]]*6))
        for h in plan['head_order']:
            prefix=f'{root}/head_{h}/'; slot=f'{root}-h{h}-t001'
            store(prefix+'ROOT_WITNESS.json',dict(native_vector_sha256=sha,expected=sha,reset_seed=123))
            store(prefix+f'capture_{root}.jsonl.gz',[
                dict(kind='initial',physical_root_sha256=sha,initial_success=False),query(0),control(0),query(1)],True)
            head=dict(head=h,cut_status='ELIGIBLE',branches=[])
            counts['controls']+=1; counts['capture_controls']+=1; counts['renders']+=2
            counts['resets']+=1; counts['active_queries']+=2
            for arm in arms:
                terminal=dict(kind='terminal',run_id='fixture',arm=arm,status=branch_status,committed_controls=end-1,
                    next_absolute_control=end,schedule_digest=sha,pending_budget_operation=None)
                restore=dict(kind='a2_restore',run_id='fixture',binding=spec['binding'],cut_id=slot,arm=arm,
                    schedule_digest=sha,first_block=[dict(control=c,action=[.2,.1]) for c in range(1,7)])
                entries=[restore]
                for c in range(1,end):
                    if c>=7 and (c-1)%6==0:
                        entries.append(query(c))
                    entries.extend([dict(kind='a2_selected_source',control=c,action=[.2,.1]),
                                    control(c,c==end-1 and branch_status=='SUCCESS')])
                entries.append(terminal)
                store(prefix+f'A2_BRANCH_{slot}_{arm}.jsonl.gz',entries,True)
                head['branches'].append(terminal)
                counts['controls']+=end-1; counts['branch_controls']+=end-1
                counts['restores']+=1; counts['renders']+=end; counts['active_queries']+=len(range(7,end,6))
            result['roots'][0]['heads'].append(head)
        counts['physics_steps']=50*counts['controls']; result['budget']['counts']=counts
        return bodies,spec,result

    def test_full_native_success_and_timeout_are_accepted(self):
        for status,end in [('SUCCESS',2),('TIMEOUT',1000)]:
            with self.subTest(status=status):
                files,spec,result=self.fixture(status,end)
                verified=check(files.__getitem__,spec,result)
                self.assertEqual(verified['counts'],result['budget']['counts'])
                self.assertEqual(len(verified['branch_outcomes']),6)

    def test_premature_timeout_is_rejected(self):
        files,spec,result=self.fixture('TIMEOUT',999)
        with self.assertRaisesRegex(ValueError,'Full native timeout'):
            check(files.__getitem__,spec,result)

    def test_wrong_committed_action_and_ledger_are_rejected(self):
        files,spec,result=self.fixture()
        changed=copy.deepcopy(result)
        changed['budget']['counts']['physics_steps']+=50
        with self.assertRaisesRegex(ValueError,'ledger differs'):
            check(files.__getitem__,spec,changed)
        name=next(k for k in files if 'A2_BRANCH' in k)
        journal=[json.loads(line) for line in gzip.decompress(files[name]).splitlines()]
        next(r for r in journal if r['kind']=='control')['action']=[.3,.1]
        files[name]=gzip.compress(b'\n'.join(json.dumps(r).encode() for r in journal))
        with self.assertRaisesRegex(ValueError,'commitment action differs'):
            check(files.__getitem__,spec,result)

    def test_wrong_query_clock_is_rejected(self):
        files,spec,result=self.fixture('TIMEOUT',1000)
        name=next(k for k in files if 'A2_BRANCH' in k)
        journal=[json.loads(line) for line in gzip.decompress(files[name]).splitlines()]
        next(r for r in journal if r['kind']=='query')['plan']['queried_at']+=1
        files[name]=gzip.compress(b'\n'.join(json.dumps(r).encode() for r in journal))
        with self.assertRaisesRegex(ValueError,'query clock differs'):
            check(files.__getitem__,spec,result)


if __name__=='__main__':
    unittest.main()
