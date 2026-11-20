"""Exact bounded CPU process profile, including its original nested OS evidence."""
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import re

PROFILE_SHA256='229a853561dd8489bcfecaf03d64beaefbe3c971193a429f9b329d8291accea3'
RUN_ID='ab_a_next_a2_process_20261113_001'
REF='lotus30/doastra-ab-a-next-a2-process-20261113-001'


def profile():
    path=Path(__file__).with_name('ab_a_profile_base.py')
    if not path.exists():path=Path(__file__).with_name('a1_ci_transfer.py')
    if hashlib.sha256(path.read_bytes()).hexdigest()!=PROFILE_SHA256:raise RuntimeError('Pinned CPU archive profile differs')
    spec=importlib.util.spec_from_file_location('ab_a_process_pinned_profile',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    module.RUN_ID,module.REF=RUN_ID,REF
    module.REQUIRED={'INPUTS.json','cloud_journal_audit.py','qualification_process.py','process_cpu_rehearsal.py',
        'process_fixture_entry.py','COMPUTE.json','MANIFEST.json'}
    module.OPTIONAL={'PROCESS_REHEARSAL.json','FIXTURE_STATE.json'}
    original=module.parse_spec
    def parse(raw,base):
        base.require(len(raw.encode())<=base.MAX_JSON_BYTES,'process_spec_too_large')
        value=json.loads(raw);members=value['archive']['files'];indexed={}
        base.require(type(members)is list and 7<=len(members)<=48,'invalid_process_member_count')
        for row in members:
            base.require(type(row)is dict and set(row)=={'name','bytes','sha256'},'invalid_process_member')
            name=row['name'];base.require(isinstance(name,str),'invalid_process_member_name');nested=re.fullmatch(
                r'process/(start|resume|failure)/(REQUEST|READY|OS_VERIFIED|RESULT|RETURN)\.json|process/(start|resume|failure)/(STDOUT|STDERR)\.txt',name)
            base.require((name in module.REQUIRED|module.OPTIONAL or nested) and name not in indexed,'invalid_process_member_name')
            base.require(type(row['bytes'])is int and 0<=row['bytes']<=module.MAX_MEMBER_BYTES
                and isinstance(row['sha256'],str) and base.SHA256.fullmatch(row['sha256']),'invalid_process_member_proof')
            indexed[name]=row
        base.require(sum(r['bytes'] for r in members)<=module.MAX_ARCHIVE_BYTES,'process_evidence_bound_exceeded')
        projected=copy.deepcopy(value)
        projected['archive']['files']=[r for r in members if r['name'] in module.REQUIRED|module.OPTIONAL]
        original(json.dumps(projected),base)  # Unchanged credential/provider/identity/header contract.
        return value
    module.parse_spec=parse
    return module


def load_base(path=None):return profile().load_base(path)
def parse_spec(raw,base):return profile().parse_spec(raw,base)
def transfer(spec,opener,base):return profile().transfer(spec,opener,base)


if __name__=='__main__':raise SystemExit(profile().main())
