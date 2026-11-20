"""Read local VM training files through official CLI HTTP transport, no kernel execution."""
from pathlib import Path
import datetime
import json
import signal
from entry import configure,SESSION,ENDPOINT,BASE
from monitor import get_json
state=configure();s=state.get_session(SESSION)
if s.endpoint!=ENDPOINT:raise ValueError("Wrong runtime")
from colab_cli.contents import ContentsClient
client=ContentsClient(s)
result=dict(observed_at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
def bound(signum,frame):raise TimeoutError("Training file observation timeout")
previous=signal.signal(signal.SIGALRM,bound)
try:
    for name in ("B1_TRAIN_DISPATCH.json","B1_TRAIN_STATUS.json","RUNTIME_OWNER.json"):
        try:
            signal.alarm(20);result[name]=get_json(client,"/content/doastra_round2/"+name);signal.alarm(0)
        except FileNotFoundError:signal.alarm(0);result[name]="NOT_PRESENT"
    print(json.dumps(result,indent=2))
    path=BASE/"observations"/("B1_TRAIN_OBSERVATION_"+datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%S")+".json")
    with path.open("x") as f:json.dump(result,f,indent=2)
finally:signal.alarm(0);signal.signal(signal.SIGALRM,previous)
