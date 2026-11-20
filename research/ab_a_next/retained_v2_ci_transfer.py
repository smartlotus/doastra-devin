"""Exact retained-reset CPU archive profile,including all100original NPZ inputs."""
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import re

PROFILE_SHA256='229a853561dd8489bcfecaf03d64beaefbe3c971193a429f9b329d8291accea3'
RUN_ID='ab_a_next_a2_retained_resets_20261113_002'
REF='lotus30/doastra-ab-a-next-a2-retained-resets-20261113-002'


def profile():
    path=Path(__file__).with_name('ab_a_profile_base.py')
    if not path.exists():path=Path(__file__).with_name('a1_ci_transfer.py')
    if hashlib.sha256(path.read_bytes()).hexdigest()!=PROFILE_SHA256:raise RuntimeError('Pinned retained CPU profile differs')
    spec=importlib.util.spec_from_file_location('ab_a_retained_pinned_profile',path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    module.RUN_ID,module.REF=RUN_ID,REF
    module.REQUIRED={'INPUTS.json','cloud_journal_audit.py','retained_reset_cpu.py','original_A_encoder.py','COMPUTE.json','MANIFEST.json'}
    module.OPTIONAL={'RETAINED_RESETS.json'};original=module.parse_spec
    def parse(raw,base):
        base.require(len(raw.encode())<=base.MAX_JSON_BYTES,'retained_spec_too_large');value=json.loads(raw);members=value['archive']['files'];seen=set()
        base.require(type(members)is list and 6<=len(members)<=107,'retained_member_count_differs')
        for row in members:
            base.require(type(row)is dict and set(row)=={'name','bytes','sha256'},'invalid_retained_member')
            name=row['name'];base.require(isinstance(name,str) and (name in module.REQUIRED|module.OPTIONAL or re.fullmatch(r'original_states/[0-9]+\.npz',name))
                and name not in seen and type(row['bytes'])is int and 0<row['bytes']<=module.MAX_MEMBER_BYTES
                and isinstance(row['sha256'],str) and base.SHA256.fullmatch(row['sha256']),'invalid_retained_member_proof');seen.add(name)
        base.require(sum(r['bytes'] for r in members)<=module.MAX_ARCHIVE_BYTES,'retained_archive_expanded_bound')
        projected=copy.deepcopy(value);projected['archive']['files']=[r for r in members if r['name'] in module.REQUIRED|module.OPTIONAL]
        original(json.dumps(projected),base);return value
    module.parse_spec=parse;return module


def load_base(path=None):return profile().load_base(path)
def parse_spec(raw,base):return profile().parse_spec(raw,base)
def transfer(spec,opener,base):return profile().transfer(spec,opener,base)


if __name__=='__main__':raise SystemExit(profile().main())
