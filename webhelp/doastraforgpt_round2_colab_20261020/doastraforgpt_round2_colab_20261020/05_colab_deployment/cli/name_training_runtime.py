from pathlib import Path
from datetime import datetime,timezone
import json,os,uuid
base=Path("/content/doastra_round2")
path=base/"RUNTIME_OWNER.json"
owner=json.loads(path.read_text())
if owner["owner_chat"]!="01a158e1-23f9-7570-80d0-b95fceef8c86":raise ValueError("Owner differs")
owner.update(display_name="Doastra | B1 CubePlace | Base30 ACT Training | T4",
             purpose="Train standalone base30 ACT seed886101 fixed10000 updates;2400s active cap; full checkpoint every250",
             observed_at_utc=datetime.now(timezone.utc).isoformat(),
             training_scope="STANDALONE_BASE30_NOT_COMPLETE_PAIRED120_CAMPAIGN")
for target in (path,Path("/content/drive/MyDrive/doastra_round2/runtime_registry")/(owner["name"]+".json")):
    current=json.loads(target.read_text())
    if current["owner_chat"]!=owner["owner_chat"]:raise ValueError("Runtime owner changed")
    temp=target.with_name(target.name+"."+uuid.uuid4().hex+".tmp")
    temp.write_text(json.dumps(owner,indent=2));os.replace(temp,target)
print(json.dumps(owner,indent=2))
