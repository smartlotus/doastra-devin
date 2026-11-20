"""Read-only display for one explicitly bound pi0 attempt."""
import argparse,json,time
from pathlib import Path
def read(p):return json.loads(Path(p).read_text('utf-8-sig'))
def status(binding):
 binding=Path(binding)
 if not binding.is_file():return dict(status='BINDING_NOT_READY',binding=str(binding))
 b=read(binding);run=Path(b['run_dir']);value=dict(scope=b['scope'],run=str(run),status='NOT_STARTED',actual_optimizer_updates='NOT_OBSERVED')
 if (run/'FINAL_ACCEPTANCE.json').is_file():return dict(value,**read(run/'FINAL_ACCEPTANCE.json'))
 if (run/'CONTROLLER_FINAL.json').is_file():return dict(value,status='CONTROLLER_CLOSED',controller=read(run/'CONTROLLER_FINAL.json'))
 if (run/'BINDING.json').is_file():
  owned=read(run/'BINDING.json');value.update(status='OWNED_ENDPOINT',endpoint=owned['endpoint'],notebook_uuid=owned['notebook_uuid'])
 elif (run/'INTENT.json').is_file():value['status']='ASSIGNMENT_INTENT_RESULT_NOT_YET_OBSERVED'
 observations=list(run.glob('OBSERVATION_*.json'))
 if observations:
  last=max(observations,key=lambda p:int(p.stem.split('_')[-1]));seen=read(last)
  value.update(observation_age_seconds=round(time.time()-seen['epoch'],1),cloud_state=seen.get('files',{}).get('work/STATE.json','NOT_OBSERVED'),unavailable=seen.get('unavailable',[]))
 return value
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--binding',required=True);p.add_argument('--watch',action='store_true');a=p.parse_args()
 try:
  while True:
   print(json.dumps(status(a.binding),ensure_ascii=False,indent=2),flush=True)
   if not a.watch:break
   time.sleep(5)
 except KeyboardInterrupt:pass
