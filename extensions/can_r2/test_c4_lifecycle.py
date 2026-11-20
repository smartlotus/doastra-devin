"""Concrete C301/C302 and native-provider boundary regressions; no VM/native."""
import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace as NS
import unittest
import uuid
from unittest.mock import patch
from extensions.can_r2 import c4_allocation as allocation
from extensions.can_r2.c4_local_deadline import release_flow
from extensions.can_r2.c4_provider import system_runner


class AbsoluteReleaseTests(unittest.TestCase):
    def test_original_780_to_900_counterexample_never_waits_until_960(self):
        clock=[780.];calls=[]
        def runner(cmd,**kw):
            calls.append((cmd[-1],kw['timeout'],kw['env']['CAN_C4_API_DEADLINE']))
            clock[0]+=kw['timeout'];raise subprocess.TimeoutExpired(cmd,kw['timeout'])
        result=release_flow(['fixture-cli'],dict(endpoint='own'),900,runner=runner,clock=lambda:clock[0])
        self.assertEqual(clock[0],900);self.assertEqual([x[1] for x in calls],[60,30,30]);self.assertEqual(result['status'],'RELEASE_UNKNOWN');self.assertFalse(result['provider_release_guaranteed'])

    def test_only_fresh_official_absence_confirms_release(self):
        clock=[100.];commands=[]
        def runner(cmd,**kw):
            commands.append(cmd);clock[0]+=1
            return NS(returncode=0,stdout=json.dumps(dict(status='OFFICIAL_ACCOUNT_INVENTORY',endpoints=['other-owner'])) if cmd[-1]=='inventory-json' else 'accepted',stderr='')
        result=release_flow(['fixture'],dict(endpoint='own'),200,runner,lambda:clock[0])
        self.assertEqual(result['status'],'RELEASE_CONFIRMED_BY_OFFICIAL_ABSENCE');self.assertEqual(len(commands),2)


@unittest.skipUnless(sys.platform=='linux','Uses real process creation identity and installed SDK models')
class AllocationTests(unittest.TestCase):
    def prepare(self,folder):
        r=Path(folder);owner='fixture-owner';session='fixture-session'
        allocation.save(r/'ALLOCATION_REQUEST.json',dict(owner_chat=owner,session=session,epoch=time.time()-1,intent_nonce='nonce',allocation_not_after_epoch=time.time()+60,prior_endpoints=['preexisting']))
        (r/'CPU_PREPARATION_CONTRACT.json').write_text('{}')
        allocation.save(r/'DEADLINE_OWNER.json',dict(pid=os.getpid(),start_ticks=allocation.ticks(os.getpid())))
        class Store:
            value=None;fail=False
            def get(self,name):return self.value
            def add(self,value):
                if self.fail:raise OSError('fixture store failure after provider allocation')
                self.value=value
        proxy=NS(token='fixture-token-not-real',url='https://fixture.invalid',expires_at=lambda:datetime.datetime.now(datetime.timezone.utc))
        response=NS(endpoint='own-new',runtime_proxy_info=proxy)
        class Client:
            assign_count=0;get_count=0;stop=[];lost=False;lookup=response
            def assign(self,*args,**kw):
                self.assign_count+=1
                if self.lost:raise OSError('fixture response lost after service creation')
                return response
            def _get_assignment(self,notebook_hash,**kw):self.get_count+=1;self.last_hash=str(notebook_hash);return self.lookup
            def list_assignments(self):return [NS(endpoint='other-new')]
            def unassign(self,endpoint):self.stop.append(endpoint)
        return r,owner,session,NS(client=Client(),store=Store()),response

    def test_lost_response_recovers_only_exact_notebook_without_second_assign(self):
        with tempfile.TemporaryDirectory() as folder:
            r,owner,session,state,_=self.prepare(folder);state.client.lost=True;allocation.install_capture(r,state,owner,session);ident=uuid.uuid4()
            with self.assertRaises(OSError):state.client.assign(ident,variant='DEFAULT',accelerator='NONE',shape=None)
            result=allocation.reconcile(r,state,owner,session,time.time()+1)
            self.assertEqual(result['status'],'OWN_ALLOCATION_BOUND_SAME_ATTEMPT');self.assertEqual(state.client.assign_count,1);self.assertEqual(state.client.last_hash,str(ident));self.assertEqual(state.client.stop,[])
            binding=json.loads((r/'CPU_BINDING.json').read_text());intent=json.loads((r/'ALLOCATION_REQUEST.json').read_text());self.assertEqual(binding['allocation_epoch'],intent['epoch'])

    def test_store_failure_keeps_own_binding_for_existing_guard(self):
        with tempfile.TemporaryDirectory() as folder:
            r,owner,session,state,_=self.prepare(folder);state.store.fail=True;allocation.install_capture(r,state,owner,session)
            with self.assertRaises(OSError):state.client.assign(uuid.uuid4(),variant='DEFAULT',accelerator='NONE',shape=None)
            self.assertTrue((r/'CPU_BINDING.json').exists());self.assertTrue((r/'ASSIGN_RESPONSE_PROOF.json').exists());self.assertEqual(state.client.assign_count,1)

    def test_inventory_difference_never_becomes_ownership_or_other_stop(self):
        with tempfile.TemporaryDirectory() as folder:
            r,owner,session,state,_=self.prepare(folder);state.client.lost=True;state.client.lookup=NS(token='allocation-not-created');allocation.install_capture(r,state,owner,session)
            with self.assertRaises(OSError):state.client.assign(uuid.uuid4(),variant='DEFAULT',accelerator='NONE',shape=None)
            result=allocation.reconcile(r,state,owner,session,time.time()+1)
            self.assertEqual(result['status'],'ALLOCATION_UNKNOWN_NO_REPLAY');self.assertFalse((r/'CPU_BINDING.json').exists());self.assertEqual(state.client.stop,[])

    def test_guard_must_precede_the_only_real_assign(self):
        with tempfile.TemporaryDirectory() as folder:
            r,owner,session,state,_=self.prepare(folder);allocation.install_capture(r,state,owner,session)
            with patch.object(allocation,'guard_alive',return_value=False):
                with self.assertRaises(RuntimeError):state.client.assign(uuid.uuid4(),variant='DEFAULT',accelerator='NONE',shape=None)
            self.assertEqual(state.client.assign_count,0);self.assertFalse((r/'ASSIGN_CALL.json').exists())


class NativeProviderTests(unittest.TestCase):
    def test_native_python_is_replaced_only_for_the_pinned_public_cli(self):
        with tempfile.TemporaryDirectory() as folder:
            base=Path(folder);system=base/'system-python';system.write_text('fixture');script=base/'source/public.py';script.parent.mkdir();script.write_text('#fixture')
            calls=[];run=system_runner(base,dict(storage=dict(source_file='public.py')),str(system),runner=lambda cmd,**kw:calls.append((cmd,kw)))
            run([sys.executable,'-B',str(script),'put'],timeout=7)
            self.assertEqual(calls[0][0][0],str(system.resolve()));self.assertEqual(calls[0][1]['timeout'],7)
            with self.assertRaises(ValueError):run([sys.executable,'-B','other.py'])


if __name__=='__main__':unittest.main()
