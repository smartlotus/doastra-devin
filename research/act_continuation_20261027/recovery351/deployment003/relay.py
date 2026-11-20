"""Bound adaptation of original host/worker relay; handshake and Store unchanged."""
import argparse
import ast
import hashlib
import importlib
import os
from pathlib import Path
import sys
from research.pusht_formal_eval_20261024.ledger import read,file_sha
from .binding import TASK,policy,require,asset


def functions(root):
    plan=policy(root)
    source=asset(root,plan['original_host_runtime'])
    original=importlib.import_module('research.act_eval_suffix_kaggle_20261026.prospective_mainline004_prefix_order.host_runtime')
    require(file_sha(original.__file__)==file_sha(source),'Actual original relay module bytes')
    relay_source=asset(root,plan['original_relay'])
    tree=ast.parse(relay_source.read_bytes())
    hits=[n for n in ast.walk(tree) if isinstance(n,ast.Constant) and n.value=='PUSHT-FORMAL-EVAL383-SUFFIX-20261024']
    require(len(hits)==1,'Exact original relay context check')
    hits[0].value=TASK
    relay_namespace={'__name__':'act_recovery351_bound_relay'}
    exec(compile(ast.fix_missing_locations(tree),str(relay_source)+'::new-task-only','exec'),relay_namespace)
    namespace=dict(vars(original),Contents=relay_namespace['Contents'],
        WorkerRelay=relay_namespace['WorkerRelay'],context_check=relay_namespace['context_check'])
    def validate(cfg):
        relay_namespace['context_check'](cfg['context'])
        require(cfg['schema']=='act-recovery351-relay003' and cfg['wall_seconds']==37800 and
                cfg['provider_cap_seconds']==37810 and cfg['eligible_episodes']==351 and
                cfg['preserved_measured']==31 and cfg['preserved_unknown']==2 and
                cfg['qualification_queries']==4 and cfg['prior_qualification_queries']==12 and
                cfg['retry'] is False,'Explicit recovery351 relay scope')
        require(cfg['context']['source_packet_sha256']==cfg['source_packet_sha256'],'Packet context')
        require(file_sha(cfg['cold']+'/CONFIG.json')==cfg['config_sha256'],'Original config identity')
        return cfg
    namespace['validate']=validate
    nodes=[n for n in ast.parse(source.read_bytes()).body if isinstance(n,ast.FunctionDef)
           and n.name in ('setup','worker','host','supervise_host')]
    require(len(nodes)==4,'Original host relay functions')
    for node in nodes:
        if node.name=='worker':
            matches=[n for n in ast.walk(node) if isinstance(n,ast.Assign) and
                     any(isinstance(t,ast.Name) and t.id=='command' for t in n.targets)]
            require(len(matches)==1,'One original worker child argv')
            matches[0].value=ast.parse("[sys.executable,'-B','-m','research.act_continuation_20261027.recovery351.deployment003.setup','run','--root',str(base)]",mode='eval').body
        if node.name=='supervise_host':
            for child in ast.walk(node):
                if isinstance(child,ast.Attribute) and isinstance(child.value,ast.Name) and child.value.id=='__spec__' and child.attr=='name':
                    child.value=ast.Name(id='_relay_module',ctx=ast.Load());child.attr='name'
    from types import SimpleNamespace
    namespace['_relay_module']=SimpleNamespace(name='research.act_continuation_20261027.recovery351.deployment003.relay')
    exec(compile(ast.fix_missing_locations(ast.Module(body=nodes,type_ignores=[])),str(source)+'::recovery351','exec'),namespace)
    return namespace


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('role',choices=('worker','host'))
    p.add_argument('--config',type=Path,required=True);p.add_argument('--private');p.add_argument('--guard')
    p.add_argument('--host-child',action='store_true');a=p.parse_args();cfg=read(a.config)
    ns=functions(cfg['cold']);ns['validate'](cfg)
    if a.role=='worker':return ns['worker'](cfg)
    if a.host_child:
        # Original supervisor uses this same immutable nonce claim directory.
        root=Path(ns['__file__']).resolve().parents[3]
        claim=read(root/'.runtime/act_eval_suffix_kaggle_20261026/prospective_mainline001/host_claims'/
                   (cfg['context']['notebook_uuid']+'.json'))
        require(claim['parent_pid']==os.getppid() and claim['config_sha256']==file_sha(a.config) and
                claim['private']==str(Path(a.private).resolve()),'Exact original host supervisor claim')
        return ns['host'](cfg,a.private,a.guard)
    return ns['supervise_host'](a.config,a.private,a.guard)


if __name__=='__main__':main()
