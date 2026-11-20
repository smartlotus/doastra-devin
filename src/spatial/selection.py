"""Offline selection contract; no expert data is fabricated."""
import random

def select_demonstrations(pool, method, count, seed, scores):
    if method not in ("current_support","random","uniform","boundary"): raise ValueError("method")
    if count<1: raise ValueError("count")
    if any(r.get("split")!="train" for r in pool): raise ValueError("Only train pool is selectable")
    if len({r["id"] for r in pool})!=len(pool): raise ValueError("duplicate demonstration id")
    eligible=[r for r in pool if method!="current_support" or r.get("support") is True]
    if len(eligible)<count: raise ValueError("insufficient eligible demonstrations")
    rng=random.Random(seed); eligible=list(eligible); rng.shuffle(eligible)
    if method in ("random","current_support"): return eligible[:count]
    groups={}
    for row in eligible: groups.setdefault(row["cell"],[]).append(row)
    if method=="boundary":
        if not set(groups)<=set(scores): raise ValueError("missing development scores")
        keys=sorted(groups,key=lambda k:(abs(scores[k]-.8),k))
    else:
        keys=sorted(groups); rng.shuffle(keys)
    result=[]
    while len(result)<count:
        for k in keys:
            if groups[k]: result.append(groups[k].pop())
            if len(result)==count: break
    return result

