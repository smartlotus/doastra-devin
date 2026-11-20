"""Cold R4 package and original production reader, no torch or provider calls."""
import json
from pathlib import Path
import sys
import time
from case_binding import prepare,preflight,read,sha,write

ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'reports/colab_maintenance_20261021/execution'


def main():
    wrapper=ROOT/'plans/act_time_mix_20261021/EXECUTION_CASE_001.json';case=read(wrapper)
    target=OUT/('validation_mx_'+str(time.time_ns()));target.mkdir()
    bound=prepare(wrapper,sha(wrapper),case['owner_thread'],target/'package',target/'assets',target/'bound',ROOT)
    actual=preflight(case,sys.executable,bound['package_root'],bound['bound_spec'])
    receipt=dict(status='MX_R4_MECHANICAL_WRAPPER_COLD_PRODUCTION_READER_PASS_CUDA_BOUNDARY',
        scientific_case_id=case['case_id'],package_sha256=case['package']['sha256'],
        wrapper_sha256=sha(wrapper),original_scientific_case_unchanged=True,production=actual,
        actual_model_loads=0,optimizer_updates=0,provider_calls=0,VM_calls=0,observed_epoch=time.time())
    write(target/'VERIFICATION.json',receipt);print(json.dumps(dict(receipt,artifact_directory=str(target))))


if __name__=='__main__':main()
