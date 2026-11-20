"""Private exact checkpoint without changing the shared checkout or index."""
from pathlib import Path
import hashlib
import argparse
import json
import os
import subprocess
import time
import uuid

BASE=Path(__file__).resolve().parent
ROOT=next(p for p in BASE.parents if (p/".git").exists())
BRANCH="codex/round2-colab-deployment-20261020"
REL=BASE.relative_to(ROOT).as_posix()


def command(*args,env=None,data=None):
    if args[0]=="git":args=("git","-c","core.longpaths=true",*args[1:])
    return subprocess.run(args,cwd=ROOT,env=env,input=data,capture_output=True,check=True).stdout


def git(*args,**kw):
    return command("git",*args,**kw).decode("utf8").strip()


def sha(data):
    return hashlib.sha256(data).hexdigest()


def own_handoff_section(data):
    marker=b"## Colab round2 deployment ("
    start=data.index(marker)
    end=data.find(b"\n## ",start+len(marker))
    return data[start:] if end<0 else data[start:end]


def main(receipt_name="CHECKPOINT_BACKUP.json"):
    if Path(receipt_name).name!=receipt_name or not receipt_name.endswith(".json"):
        raise ValueError("A simple new receipt filename is required")
    receipt=BASE/receipt_name
    if receipt.exists():raise FileExistsError("Keep the earlier backup receipt; a later checkpoint needs its own receipt")
    assert git("remote","get-url","origin")=="https://github.com/smartlotus/doastraforgpt.git"
    assert json.loads(command("gh","repo","view","smartlotus/doastraforgpt","--json","isPrivate"))["isPrivate"]
    head=git("rev-parse","HEAD")
    index=Path(git("rev-parse","--git-path","index"))
    if not index.is_absolute():index=ROOT/index
    index_sha=sha(index.read_bytes())
    observed=git("ls-remote","origin","refs/heads/"+BRANCH)
    parent=observed.split()[0] if observed else head
    named=["AI_DEPLOYMENT_PLAN.md","HUMAN_DEPLOYMENT_PLAN.md","COLAB_ENV_PREFLIGHT.ipynb",
           "COLAB_ENV_SETUP.ipynb","COLAB_TRAINING_UNITS.ipynb","COLAB_PREPARATION_CHECKLIST.md",
           "ROUND2_COLAB_MANIFEST_TEMPLATE.json","SOURCE_PROVENANCE.json","DELIVERY_BUILD.json",
           "ENVIRONMENT_PAYLOAD.json","DEPLOYMENT_STATUS.json","VERIFICATION.json","HANDOFF_SECTION.md",
           "build_delivery.py","build_environment_payload.py","backup_checkpoint.py",
           "COLAB_ENV_RESUME.py","COLAB_ENV_RESUME_V2.py","CHAT_ROLE_HANDOFF.md",
           "build_b1_notebook.py","COLAB_B1_QUALIFICATION.ipynb",".gitignore",
           "B1_TRAINING_DELIVERY.md","B1_EVALUATION_HANDOFF.md","CAN_NATIVE_INPUT_HANDOFF.md","ROLE_AND_USE.md",
           "STORAGE_POLICY_UPDATE.md"]
    files=[BASE/n for n in named]
    files+=list((BASE/"portable_unit").glob("*.py"))+list((BASE/"tests").glob("*.py"))
    files += [p for p in (BASE/"cubeplace_unit").glob("*") if p.is_file() and p.suffix in (".py",".json",".md")]
    files += [p for folder in (BASE/"can_unit",BASE/"can_r2_preparation_v1") for p in folder.glob("*")
              if p.is_file() and p.suffix in (".py",".json",".md",".txt")]
    files += [p for p in (BASE/"b1_r2_preparation_v1").glob("*") if p.is_file() and p.suffix in (".json",".md")]
    files+=list((BASE/"observations").glob("*.json"))
    files+=[BASE/"ready_to_upload"/n for n in ("COLAB_ENV_SETUP.ipynb","COLAB_ENV_PREFLIGHT.ipynb","COLAB_TRAINING_UNITS.ipynb","COLAB_B1_QUALIFICATION.ipynb")]
    files += list((BASE/"exports").glob("*.tar.COMMITTED.json"))
    files += [p for p in (BASE/"cli").glob("*") if p.is_file() and p.suffix in (".py",".ps1",".bat",".md")]
    files += [p for folder in (BASE/"observations").glob("b1_cli_*") for p in folder.rglob("*")
              if p.is_file() and p.suffix in (".json",".jsonl",".log")]
    files += [p for folder in (BASE/"observations").glob("b1_trained_*") for p in folder.rglob("*")
              if p.is_file() and p.suffix in (".json",".jsonl",".log")]
    inference=BASE/"received_inference/b1_linux_base30_seed886101_final10000"
    files += [p for p in inference.glob("*.json") if p.name!="manifest.json"]
    for descriptor in ("DELIVERY_BUILD.json","ENVIRONMENT_PAYLOAD.json"):
        d=json.loads((BASE/descriptor).read_text())
        n=d.get("source_archive",d.get("archive"))
        p=BASE/"ready_to_upload"/n
        assert sha(p.read_bytes())==d["sha256"]
        files += [p,p.with_name(p.name+".sha256")]
    entries={p.relative_to(ROOT).as_posix():p.read_bytes() for p in files}
    assert all(k.startswith(REL+"/") for k in entries)
    assert sum(map(len,entries.values()))<4*1024**2
    # Only this task's own new section is added to the parent snapshot.
    # The current local handoff, including other owners, is left byte-for-byte unchanged.
    local_ops=(ROOT/".ops/PROJECT.md").read_bytes()
    parent_ops=command("git","show",parent+":.ops/PROJECT.md")
    marker=b"## Colab round2 deployment ("
    section=(BASE/"HANDOFF_SECTION.md").read_bytes()
    if marker in parent_ops:
        start=parent_ops.index(marker)
        end=parent_ops.find(b"\n## ",start+len(marker))
        if end<0:end=len(parent_ops)
        entries[".ops/PROJECT.md"]=parent_ops[:start]+section.rstrip()+b"\n\n"+parent_ops[end:].lstrip(b"\r\n")
    else:
        entries[".ops/PROJECT.md"]=parent_ops.rstrip()+b"\n\n"+section
    temp=ROOT/".runtime"/("colab_checkpoint_index_"+uuid.uuid4().hex)
    env=dict(os.environ,GIT_INDEX_FILE=str(temp))
    try:
        git("read-tree",parent,env=env)
        for p,data in entries.items():
            blob=git("hash-object","-w","--stdin",data=data)
            git("update-index","--add","--cacheinfo","100644,"+blob+","+p,env=env)
        tree=git("write-tree",env=env)
        commit=git("commit-tree",tree,"-p",parent,data=b"Prepare round2 Colab source units, isolated Linux environment installer and local evidence\n")
        changed=git("diff-tree","--no-commit-id","--name-only","-r",commit).splitlines()
        assert set(changed)<=set(entries)
        for p,data in entries.items():assert command("git","show",commit+":"+p)==data
        assert git("rev-parse","HEAD")==head and sha(index.read_bytes())==index_sha
        # Fast-forward/create only. A concurrent branch update is a real conflict, not a force-push.
        git("push","origin",commit+":refs/heads/"+BRANCH)
        remote=git("ls-remote","origin","refs/heads/"+BRANCH).split()[0]
        assert remote==commit
        assert git("rev-parse","HEAD")==head and sha(index.read_bytes())==index_sha
        # Other task owners legitimately update their sections during the push.
        # This helper never writes the local handoff; verify our own section
        # rather than rejecting unrelated concurrent progress.
        assert own_handoff_section((ROOT/".ops/PROJECT.md").read_bytes())==own_handoff_section(local_ops)
        assert all((ROOT/p).read_bytes()==v for p,v in entries.items() if p!=".ops/PROJECT.md")
        result=dict(status="VERIFIED_PRIVATE_EXACT_CHECKPOINT",branch=BRANCH,commit=commit,remote_sha=remote,
                    parent=parent,shared_head=head,shared_index_unchanged=True,local_handoff_section_unchanged=True,
                    other_owner_handoff_may_change_concurrently=True,
                    files_sha256={p:sha(v) for p,v in entries.items()},
                    included="Task source, notebooks, small source-only archives, exact user runtime inventory, local verification and own handoff section",
                    excluded="Other working edits, raw datasets, model weights, CUDA wheels/venvs, cloud results not yet produced",
                    cloud_training_ready=False,full_experiment_disaster_backup=False,
                    authorization="User project automatic code checkpoint/backup instructions; no mainline integration/public release")
        receipt.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
        print(json.dumps({k:result[k] for k in ("status","branch","commit","remote_sha")},indent=2))
    finally:
        temp.unlink(missing_ok=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--receipt-name",default="CHECKPOINT_BACKUP.json")
    args=parser.parse_args()
    main(args.receipt_name)

