"""GPU metadata only. No model construction, tensor operation, training or native simulation."""
import datetime
import json
from pathlib import Path
import re
import signal
import time

def assess(expected, devices):
    matches=[d for d in devices if re.search(r'\b'+re.escape(expected['gpu_family'])+r'\b',d['name'],re.I)
             and d['total_memory_bytes']>=expected['min_gpu_memory_bytes']
             and d['native_bf16'] is True and d['compute_capability'][0]>=8]
    return 'HARDWARE_ONLY_MATCH_NOT_SCIENTIFIC_ADMISSION' if matches else 'OBSERVED_DEVICE_MISMATCH'

def main(expected):
    started=time.monotonic()
    result=dict(scope='HARDWARE_METADATA_ONLY',requested=expected,observed_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        status='UNKNOWN',devices=[],model_constructions=0,tensor_operations=0,optimizer_updates=0,simulation_controls=0,
        scientific_admission=False)
    def expired(*unused):raise TimeoutError('Hardware metadata deadline')
    signal.signal(signal.SIGALRM,expired);signal.setitimer(signal.ITIMER_REAL,90)
    try:
        import torch
        result['torch_version']=torch.__version__
        if not torch.cuda.is_available():
            result['status']='OBSERVED_NO_CUDA'
        else:
            count=torch.cuda.device_count()
            if count>8:raise ValueError('Unexpected GPU count outside finite metadata scope')
            for i in range(count):
                with torch.cuda.device(i):
                    p=torch.cuda.get_device_properties(i)
                    result['devices'].append(dict(index=i,name=p.name,total_memory_bytes=int(p.total_memory),
                        compute_capability=list(torch.cuda.get_device_capability(i)),
                        native_bf16=bool(torch.cuda.is_bf16_supported(including_emulation=False))))
            result['status']=assess(expected,result['devices'])
    except BaseException as exc:
        result.update(status='UNKNOWN_METADATA_ERROR',error_type=type(exc).__name__)
    finally:
        signal.setitimer(signal.ITIMER_REAL,0)
        result['elapsed_seconds']=time.monotonic()-started
        Path('HARDWARE.json').write_text(json.dumps(result,indent=2)+'\n')
    if result['status']!='HARDWARE_ONLY_MATCH_NOT_SCIENTIFIC_ADMISSION':raise SystemExit(2)
    return result
