"""Fetch the completed qualification ZIP and verify it before local extraction."""
from pathlib import Path,PurePosixPath
import hashlib
import json
import datetime
import signal
import zipfile
from entry import configure,SESSION,ENDPOINT,BASE

state=configure();session=state.get_session(SESSION)
if session.endpoint!=ENDPOINT:raise RuntimeError("Wrong runtime assignment")
from colab_cli.contents import ContentsClient
client=ContentsClient(session)
folder=BASE/"observations"/("b1_cli_"+datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%S"))
folder.mkdir()
def bound(signum,frame):raise TimeoutError("Evidence fetch timed out")
previous=signal.signal(signal.SIGALRM,bound)
try:
    signal.alarm(30)
    receipt_path=folder/"EXPORT_RECEIPT.json"
    client.download("/content/doastra_round2/B1_CLI_EXPORT_RECEIPT.json",str(receipt_path))
    signal.alarm(0)
    receipt=json.loads(receipt_path.read_text())
    remote=Path(receipt["archive"])
    if str(remote.parent)!="/content/doastra_round2" or not remote.name.startswith("B1_CLI_QUALIFICATION_"):
        raise ValueError("Unexpected exported archive path")
    archive=folder/remote.name
    signal.alarm(30);client.download(str(remote),str(archive));signal.alarm(0)
    if archive.stat().st_size!=receipt["bytes"] or hashlib.sha256(archive.read_bytes()).hexdigest()!=receipt["sha256"]:
        raise ValueError("Downloaded qualification ZIP differs")
    with zipfile.ZipFile(archive) as z:
        seen=set();total=0
        for info in z.infolist():
            p=PurePosixPath(info.filename)
            if p.is_absolute() or ".." in p.parts or "\\" in info.filename or ":" in info.filename or info.filename in seen:
                raise ValueError("Unsafe/duplicate evidence ZIP member")
            if (info.external_attr>>16)&0o170000==0o120000 or p.suffix not in (".json",".jsonl",".log"):
                raise ValueError("Only regular evidence JSON/logs allowed")
            seen.add(info.filename);total+=info.file_size
            if total>32*1024**2 or len(seen)>1000:raise ValueError("Evidence extraction bound")
        for info in z.infolist():
            target=folder.joinpath(*PurePosixPath(info.filename).parts)
            target.parent.mkdir(parents=True,exist_ok=True)
            with target.open("xb") as out:out.write(z.read(info))
    result=json.loads((folder/"run/QUALIFICATION.json").read_text())
    print(json.dumps(dict(status="DOWNLOADED_HASH_VERIFIED_ACTUAL_B1_GPU_QUALIFICATION",folder=str(folder),qualification=result),indent=2))
finally:
    signal.alarm(0);signal.signal(signal.SIGALRM,previous)
