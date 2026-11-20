"""Positive native CPU costs need their own bounded archive profile."""
import hashlib
import io
import json
from pathlib import Path
import tarfile
import tempfile
from types import SimpleNamespace as NS
import unittest

from research.ab_a_next import native_reset_ci_transfer as profile


def body(value):return (json.dumps(value,separators=(',',':'))+'\n').encode()
def pin(name,raw):return dict(name=name,bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())
def require(value,message):
    if not value:raise ValueError(message)


def payload(directory,change=None,progress_change=None):
    sources=profile.REQUIRED-{'INPUTS.json','COMPUTE.json','MANIFEST.json'}
    files={name:b'frozen fixture source\n' for name in sources};hashes={n:hashlib.sha256(b).hexdigest() for n,b in files.items()}
    inputs=dict(run_id=profile.RUN_ID,workload='retained_home_native_reset_only',native_api_calls_cap=256,source_hashes=hashes)
    files['INPUTS.json']=body(inputs)
    compute=dict(run_id=profile.RUN_ID,automatic_replay=False,pins_sha256=hashlib.sha256(files['INPUTS.json']).hexdigest(),source_sha256=hashes['cloud_journal_audit.py'],
        code_hashes=hashes,native_calls=212,native_api_completed=212,model_loads=0,policy_queries=0,optimizer_updates=0,new_Y_labels=0,physics_steps=0,renders=0,
        status='CPU_COMPUTED_DURABLE_UPLOAD_PENDING',error=None)
    if change:compute.update(change)
    progress=dict(native_calls=212,native_api_completed=212)
    if progress_change:progress.update(progress_change)
    files['COMPUTE.json']=body(compute);files['NATIVE_RESET_PROGRESS.json']=body(progress)
    files['NATIVE_RESET_RECORDS.json']=body(dict(rows=[]));files['NATIVE_RESET_AUDIT.json']=body(dict(fixture=True))
    files['MANIFEST.json']=body(dict(files=[pin(n,b) for n,b in files.items()]))
    path=Path(directory)/'archive.tar.gz'
    with tarfile.open(path,'w:gz') as archive:
        for name,raw in files.items():
            member=tarfile.TarInfo(name);member.size=len(raw);archive.addfile(member,io.BytesIO(raw))
    return path,dict(archive=dict(files=[pin(n,b) for n,b in files.items()]))


class NativeResetTransferTests(unittest.TestCase):
    def test_positive_native_cost_is_accepted_only_in_its_bound_profile(self):
        with tempfile.TemporaryDirectory() as temp:
            path,spec=payload(temp)
            profile.verify_payload(path,spec,NS(require=require,verify_members=lambda p,s:None))

    def test_budget_overrun_or_hidden_control_work_is_rejected(self):
        for change in (dict(native_calls=257),dict(native_api_completed=213),dict(physics_steps=1),dict(policy_queries=1),dict(renders=1)):
            with self.subTest(change=change),tempfile.TemporaryDirectory() as temp:
                path,spec=payload(temp,change=change)
                with self.assertRaises(ValueError):profile.verify_payload(path,spec,NS(require=require,verify_members=lambda p,s:None))

    def test_progress_and_compute_must_charge_the_same_native_attempt(self):
        with tempfile.TemporaryDirectory() as temp:
            path,spec=payload(temp,progress_change=dict(native_api_completed=211))
            with self.assertRaises(ValueError):profile.verify_payload(path,spec,NS(require=require,verify_members=lambda p,s:None))


if __name__=='__main__':unittest.main()
