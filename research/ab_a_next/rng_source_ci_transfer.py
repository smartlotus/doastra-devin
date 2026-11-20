"""Frozen dependency/RNG source qualification archive profile."""
import hashlib
import importlib.util
from pathlib import Path

PROFILE_SHA256='229a853561dd8489bcfecaf03d64beaefbe3c971193a429f9b329d8291accea3'
RUN_ID='ab_a_next_a2_rng_source_20261113_001'
REF='lotus30/doastra-ab-a-next-a2-rng-source-20261113-001'


def profile():
    path=Path(__file__).with_name('ab_a_profile_base.py')
    if not path.exists():path=Path(__file__).with_name('a1_ci_transfer.py')
    if hashlib.sha256(path.read_bytes()).hexdigest()!=PROFILE_SHA256:raise RuntimeError('Frozen transfer profile differs')
    spec=importlib.util.spec_from_file_location('ab_a_rng_source_profile',path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    module.RUN_ID,module.REF=RUN_ID,REF
    module.REQUIRED={'INPUTS.json','cloud_journal_audit.py','frozen_rng_cpu.py','frozen_rng_worker.py','ORIGINAL_ENV_STACK_MANIFEST.json','COMPUTE.json','MANIFEST.json'}
    module.OPTIONAL={'FROZEN_RNG_AUDIT.json','FROZEN_RNG_SOURCES.json','FROZEN_RNG_RECORDS.json'}
    return module


def load_base(path=None):return profile().load_base(path)
def parse_spec(raw,base):return profile().parse_spec(raw,base)
def transfer(spec,opener,base):return profile().transfer(spec,opener,base)


if __name__=='__main__':raise SystemExit(profile().main())
