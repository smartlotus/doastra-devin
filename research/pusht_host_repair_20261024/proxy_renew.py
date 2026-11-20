"""Refresh only original UUID proxy credentials at an actual expiry boundary."""
import time
import uuid


class RefreshingContents:
    def __init__(self,client,expiry,endpoint,refresh,event):
        self.client=client;self.expiry=expiry;self.endpoint=endpoint
        self.refresh=refresh;self.event=event;self.generation=0
    def ensure(self):
        if self.expiry>time.time()+300:return
        candidate=self.refresh()
        if candidate['endpoint']!=self.endpoint or candidate['expiry']<=time.time()+300:
            raise ValueError('Original endpoint fresh proxy identity required')
        self.client=candidate['client'];self.expiry=candidate['expiry'];self.generation+=1
        self.event(dict(generation=self.generation,endpoint=self.endpoint,expires_at_epoch=self.expiry,epoch=time.time()))
    def download(self,*args,**kwargs):
        self.ensure();return self.client.download(*args,**kwargs)
    def upload(self,*args,**kwargs):
        self.ensure();return self.client.upload(*args,**kwargs)


def original_proxy(api,owned,binding,make_contents):
    from colab_cli.client import Assignment,Variant,Accelerator,Shape
    from colab_cli.state import SessionState
    current=api._get_assignment(uuid.UUID(owned['notebook_uuid']),variant=Variant.GPU,accelerator=Accelerator.T4,shape=Shape(0))
    if not isinstance(current,Assignment) or current.endpoint!=owned['endpoint']:
        raise ValueError('Original UUID endpoint changed')
    proxy=current.runtime_proxy_info;expires=proxy.expires_at()
    session=SessionState(name=binding['alias'],endpoint=owned['endpoint'],token=proxy.token,url=proxy.url,
        token_expires_at=expires,variant='GPU',accelerator='T4',machine_shape=Shape(0).name)
    return dict(client=make_contents(session),expiry=expires.timestamp(),endpoint=current.endpoint)
