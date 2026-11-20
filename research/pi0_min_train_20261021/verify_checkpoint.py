"""CPU fault/replay test of production state functions, explicitly not pi0 training."""
import argparse
import copy
from pathlib import Path
import subprocess
import sys
import torch
from .core import read, sha, write
from .entry import compare
from .worker import frozen, parameters, restore, save


def build():
    torch.manual_seed(142)
    model = torch.nn.Module()
    model.expert = torch.nn.Linear(2,2)
    model.base = torch.nn.Linear(2,2)
    for p in model.base.parameters(): p.requires_grad = False
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=.01, foreach=False)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: 1/(1+step))
    return model, optimizer, scheduler


def update(model, optimizer, scheduler):
    value = torch.randn(1,2)
    loss = model.expert(value).square().mean()
    loss.backward()
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    scheduler.step()
    return float(loss.detach())


def commit(path, role):
    return dict(tier="CPU_LOCAL_FIXTURE_ONLY_NO_PROVIDER", sha256=sha(path), role=role)


def child(root, phase):
    root = Path(root)
    model, optimizer, scheduler = build()
    identity = {"fixture": "2x2_not_pi0"}
    hashes = frozen(model)
    if phase == "main":
        for _ in range(2): update(model,optimizer,scheduler)
        save(root,"step2",model,optimizer,scheduler,2,identity,hashes,[],commit)
    else:
        state = torch.load(root/"checkpoints/step2.pt", map_location="cpu", weights_only=False)
        bad = copy.deepcopy(state)
        bad["sampler"]["cursor"] = 1
        try: restore(model,optimizer,scheduler,bad,identity,hashes)
        except ValueError: pass
        else: raise AssertionError("Wrong sampler cursor accepted")
        restore(model,optimizer,scheduler,state,identity,hashes)
    loss = update(model,optimizer,scheduler)
    write(root/(phase+".json"),dict(loss=loss,frozen_unchanged=frozen(model)==hashes))
    save(root,phase+"_step3",model,optimizer,scheduler,3,identity,hashes,[],commit)


def run(root):
    root = Path(root).resolve()
    root.mkdir(exist_ok=False)
    for phase in ("main","replay"):
        result = subprocess.run([sys.executable,"-B","-m","research.pi0_min_train_20261021.verify_checkpoint",
                                 "--root",str(root),"--phase",phase],check=True)
    main = torch.load(root/"checkpoints/main_step3.pt",map_location="cpu",weights_only=False)
    replay = torch.load(root/"checkpoints/replay_step3.pt",map_location="cpu",weights_only=False)
    for key in ("parameters","optimizer","scheduler","rng","frozen_hashes","sampler","parameter_order"):
        compare(main[key],replay[key],0,0,key)
    assert read(root/"main.json")==read(root/"replay.json")
    assert read(root/"main.json")["frozen_unchanged"] is True
    return dict(status="CPU_CHECKPOINT_FUNCTIONS_FRESH_PROCESS_EXACT_REPLAY_PASS",
        fixture="2x2 linear fixture, not pi0; no model asset/tokenizer/provider calls",
        tested="production save/restore/compare and wrong sampler cursor rejection",
        actual_pi0_optimizer_updates=0, actual_pi0_loads=0, actual_GPU_calls=0,
        actual_checkpoint_fixture_optimizer_calls=4, provider_persistence="NOT_TESTED")


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--root",required=True)
    p.add_argument("--phase",choices=("main","replay"))
    p.add_argument("--output")
    args=p.parse_args()
    if args.phase: child(args.root,args.phase)
    else:
        result=run(args.root)
        write(args.output,result)
        print(__import__("json").dumps(result))
