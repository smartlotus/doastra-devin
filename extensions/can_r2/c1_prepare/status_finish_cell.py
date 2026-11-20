"""Read only the exact C1 preparation worker and its persisted phase logs."""
from pathlib import Path
import json
import time

base=Path('/content/doastra_can_c1_prepare_v1/dependency_revision');dispatch=json.loads((base/'FINISH_DISPATCH.json').read_text())
p=Path('/proc/'+str(dispatch['pid'])+'/stat');live=False;process_state=None
if p.exists():
    fields=p.read_text().rsplit(') ',1)[1].split();process_state=fields[0]
    live=int(fields[19])==dispatch['proc_start_ticks'] and process_state!='Z'
terminal=base/'run_buildtools_revision/FINAL_RESULT.json'
logs=sorted((base/'run_buildtools_revision').glob('*.log'),key=lambda x:x.stat().st_mtime)
print(json.dumps(dict(observed_epoch=time.time(),worker=dispatch,exact_worker_live=live,process_state=process_state,
      final=json.loads(terminal.read_text()) if terminal.exists() else None,
      phase_logs=[dict(name=x.name,bytes=x.stat().st_size) for x in logs],
      latest_log_tail=logs[-1].read_text(errors='replace')[-2400:] if logs else None),indent=2))
