"""Download the small final evidence and explicitly needed minimal inference package."""
from pathlib import Path,PurePosixPath
from datetime import datetime,timezone
import json,hashlib,signal,zipfile
from entry import configure,SESSION,ENDPOINT,BASE


def unpack_evidence(archive,folder):
    with zipfile.ZipFile(archive) as z:
        seen=set();total=0
        for item in z.infolist():
            path=PurePosixPath(item.filename)
            if path.is_absolute() or ".." in path.parts or "\\" in item.filename or ":" in item.filename or item.filename in seen:
                raise ValueError("Unsafe evidence member")
            if path.suffix not in (".json",".jsonl",".log") or (item.external_attr>>16)&0o170000==0o120000:
                raise ValueError("Unexpected evidence file type")
            seen.add(item.filename);total+=item.file_size
            if total>32*1024**2 or len(seen)>1000:raise ValueError("Evidence extraction cap")
        for item in z.infolist():
            target=folder.joinpath(*PurePosixPath(item.filename).parts)
            target.parent.mkdir(parents=True,exist_ok=True)
            with target.open("xb") as f:f.write(z.read(item))


def main():
    state=configure();s=state.get_session(SESSION)
    if s.endpoint!=ENDPOINT:raise ValueError("Wrong assignedVM")
    from colab_cli.contents import ContentsClient
    client=ContentsClient(s)
    folder=BASE/"observations"/("b1_trained_"+datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S"))
    folder.mkdir()
    def timeout(signum,frame):raise TimeoutError("Download timed out; preserve partial and inspect")
    previous=signal.signal(signal.SIGALRM,timeout)
    def download(remote,target,expected_sha=None,expected_size=None):
        signal.alarm(180)
        client.download(remote,str(target))
        signal.alarm(0)
        if expected_size is not None and target.stat().st_size!=expected_size:raise ValueError("Downloaded byte count differs")
        if expected_sha is not None and hashlib.sha256(target.read_bytes()).hexdigest()!=expected_sha:raise ValueError("Downloaded SHA differs")
    try:
        receipt=folder/"FINALIZATION.json"
        download("/content/doastra_round2/B1_FINALIZATION.json",receipt)
        r=json.loads(receipt.read_text())
        archive=Path(r["archive"])
        if str(archive.parent)!="/content/doastra_round2" or not archive.name.startswith("B1_TRAIN_FINAL_EVIDENCE_") or r["bytes"]>32*1024**2:
            raise ValueError("Unexpected small evidence path/size")
        target=folder/archive.name
        download(str(archive),target,r["sha256"],r["bytes"])
        unpack_evidence(target,folder)
        inference=r["summary"]["inference_export"]
        remote=Path(inference["local_archive"])
        if str(remote.parent)!="/content/doastra_round2/inference_exports" or inference["bytes"]>256*1024**2:
            raise ValueError("Unexpected minimal inference export path/size")
        destination=BASE/"received_inference"/remote.name
        destination.parent.mkdir(exist_ok=True)
        if destination.exists():raise FileExistsError("Inference export already received; verify without overwrite")
        download(str(remote),destination,inference["sha256"],inference["bytes"])
        result=dict(status="FINAL_EVIDENCE_AND_MINIMAL_INFERENCE_DOWNLOADED_HASH_VERIFIED",evidence_directory=str(folder),
            inference_archive=str(destination),inference_sha256=inference["sha256"],optimizer_checkpoint_downloaded=False,
            full_training_states_remain_in_drive=True,summary=r["summary"])
        (folder/"LOCAL_DOWNLOAD_RECEIPT.json").write_text(json.dumps(result,indent=2)+"\n")
        print(json.dumps(result,indent=2))
    finally:
        signal.alarm(0);signal.signal(signal.SIGALRM,previous)


if __name__=="__main__":main()
