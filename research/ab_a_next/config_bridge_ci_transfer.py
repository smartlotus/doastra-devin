"""Retained configuration bridge archive profile,with the full table cloud-only."""
import hashlib
import importlib.util
from pathlib import Path

PROFILE_SHA256='229a853561dd8489bcfecaf03d64beaefbe3c971193a429f9b329d8291accea3'
RUN_ID='ab_a_next_a2_config_bridge_20261113_001'
REF='lotus30/doastra-ab-a-next-a2-config-bridge-20261113-001'


def profile():
    path=Path(__file__).with_name('ab_a_profile_base.py')
    if not path.exists():path=Path(__file__).with_name('a1_ci_transfer.py')
    if hashlib.sha256(path.read_bytes()).hexdigest()!=PROFILE_SHA256:raise RuntimeError('Frozen transfer profile differs')
    spec=importlib.util.spec_from_file_location('ab_a_config_bridge_profile',path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    module.RUN_ID,module.REF=RUN_ID,REF
    module.REQUIRED={'INPUTS.json','cloud_journal_audit.py','reset_configuration_cpu.py','original_old_encoder.py','original_A_encoder.py','RESET_INPUTS.xz','COMPUTE.json','MANIFEST.json'}
    module.OPTIONAL={'RESET_CONFIG_BRIDGE.json','CONFIG_BRIDGE_RECORDS.json'}
    return module


def load_base(path=None):return profile().load_base(path)
def parse_spec(raw,base):return profile().parse_spec(raw,base)
def transfer(spec,opener,base):return profile().transfer(spec,opener,base)


if __name__=='__main__':raise SystemExit(profile().main())
