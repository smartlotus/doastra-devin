from pathlib import Path
import json
owner = json.loads(Path("/content/doastra_round2/RUNTIME_OWNER.json").read_text())
if owner["owner_chat"] != "01a158e1-23f9-7570-80d0-b95fceef8c86":
    raise RuntimeError("Runtime owner differs")
folder=Path("/content/doastra_round2/incoming")
folder.mkdir(exist_ok=True)
target=folder/"b1_base30_qualification_v2.tar"
print(json.dumps(dict(status="TASK_TRANSFER_DIRECTORY_READY",file_exists=target.exists(),
                     bytes=target.stat().st_size if target.exists() else None,path=str(target))))
