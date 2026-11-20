"""One bounded post-completion CLI action in the EXISTING evaluation wrapper.

No new observer/daemon, experiment launch, or research-state writer. The caller
passes the existing scientific completion verifier and preserves its exit code.
"""
from pathlib import Path
import json
import subprocess
import sys

from .control import storage


def after_evaluation(root,run,output,verify_closed,invoke=subprocess.run):
    root=Path(root);run=Path(run);output=Path(output);output.mkdir(exist_ok=True,parents=True)
    terminal=output/'POST_CLOSURE_STORAGE.json'
    try:
        receipt=verify_closed(run)
        identity=storage.sha(run/'EVALUATION_COMPLETE.json')
        marker=output/('storage_after_'+identity+'.json')
        if marker.exists():return dict(status='ALREADY_INVOKED_NO_REPLAY',request=str(marker))
        cold=run/'cold_archive/p2_training_to_evaluation'
        if cold.exists():
            existing=storage.completion(root,cold.relative_to(root).as_posix())
            result=dict(status='ALREADY_VERIFIED_COMPLETE',operation=existing['operation'])
            storage.atomic(terminal,result);return result
        with marker.open('x',encoding='utf8') as f:
            json.dump(dict(completion_sha256=identity,completion=receipt,action='one-shot-stage-handover',timeout_s=660),f,indent=2)
        log=output/('storage_after_'+identity+'.log')
        command=[sys.executable,'-X','utf8','-B',str(root/'operations/artifact_lifecycle/control.py'),'stage-handover']
        with log.open('x',encoding='utf8') as stream:
            child=invoke(command,cwd=root,stdout=stream,stderr=subprocess.STDOUT,timeout=660)
        if child.returncode:
            result=dict(status='DEFERRED_MAINTENANCE_COMMAND_FAILED',exit_code=child.returncode,log=str(log),research_exit_unchanged=True)
        else:
            accepted=storage.completion(root,cold.relative_to(root).as_posix())
            result=dict(status='COMPLETE_VERIFIED_POST_CLOSURE_STORAGE',operation=accepted['operation'],
                logical_reclaimed_bytes=accepted['logical_reclaimed_bytes'],log=str(log),research_exit_unchanged=True)
        storage.atomic(terminal,result);return result
    except Exception as exc:
        result=dict(status='DEFERRED_POST_CLOSURE_STORAGE',error=repr(exc),research_exit_unchanged=True)
        try:storage.atomic(terminal,result)
        except Exception:result['receipt_persisted']=False
        return result
