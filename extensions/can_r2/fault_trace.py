"""Durable high-level boundaries and Python fatal trace for a fresh diagnostic.

This log does not replace native-call accounting or infer crash causality.
"""
from pathlib import Path
import faulthandler
import json
import os
import time


class FaultTrace:
    def __init__(self, directory, max_events=128, condition=None, ledger=None):
        self.directory=Path(directory)
        self.max_events=max_events
        self.events=0
        self.calls=0
        self.condition=condition
        self.ledger=ledger
        self.previous=None
        stat=Path('/proc/self/stat')
        self.start_ticks=int(stat.read_text().rsplit(') ',1)[1].split()[19]) if stat.exists() else None
        self.stages=(self.directory/'PHASE_TRACE.jsonl').open('xb',buffering=0)
        # A raw descriptor survives Python object finalization until process
        # exit. Fresh diagnostic children may keep it open through shutdown.
        self.fault_fd=os.open(self.directory/'FATAL_PYTHON_STACK.txt',os.O_CREAT|os.O_EXCL|os.O_WRONLY,0o600)
        faulthandler.enable(file=self.fault_fd,all_threads=True)

    def event(self,label,status,**fields):
        if self.events>=self.max_events:raise RuntimeError('Diagnostic phase trace cap reached')
        if not isinstance(label,str) or not label or len(label)>128:raise ValueError('Bounded explicit phase label required')
        watermark=self.ledger() if self.ledger is not None else None
        row=dict(pid=os.getpid(),start_ticks=self.start_ticks,epoch=time.time(),condition=self.condition,
                 phase=label,status=status,event=self.events+1,previous=self.previous,
                 api_ledger_watermark=watermark,**fields)
        data=(json.dumps(row,allow_nan=False,separators=(',',':'))+'\n').encode('utf8')
        if len(data)>4096:raise ValueError('Phase record too large')
        self.stages.write(data);os.fsync(self.stages.fileno());self.events+=1
        self.previous=dict(phase=label,status=status,event=self.events)

    def call(self,label,function,*args,_trace_context=None,**kwargs):
        self.calls+=1;ident=self.calls
        context=lambda:_trace_context() if _trace_context is not None else None
        self.event(label,'ENTER',call=ident,association=context())
        try:result=function(*args,**kwargs)
        except BaseException as exc:
            self.event(label,'PYTHON_EXCEPTION',call=ident,association=context(),error_type=type(exc).__name__,error=str(exc)[:512])
            raise
        self.event(label,'RETURN',call=ident,association=context())
        return result

    def close(self):
        faulthandler.disable()
        self.stages.close();os.close(self.fault_fd)
