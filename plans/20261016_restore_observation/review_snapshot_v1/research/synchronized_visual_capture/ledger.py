"""Cumulative reservations tied to durable six-action capture checkpoints."""
from pathlib import Path
import time
from research.skill_recovery import common


class Paused(RuntimeError): pass
class Exhausted(RuntimeError): pass
class UnknownWork(RuntimeError): pass


class Ledger:
    def __init__(self, run, c, clock=time.monotonic, wall=time.time):
        self.run, self.c = Path(run), c
        self.path = self.run / "budget_ledger.json"
        self.clock, self.wall, self.last = clock, wall, clock()
        self.state = common.read_json(self.path) if self.path.exists() else dict(
            contract_digest=c["digest"], caps=c["caps"], used={k:0 for k in c["caps"]},
            case_controls={x["key"]:0 for x in c["cases"]}, committed={x["key"]:0 for x in c["cases"]},
            spent_seconds=0., pending=None, session_open=False)
        s = self.state
        if s["contract_digest"] != c["digest"] or s["caps"] != c["caps"]:
            raise ValueError("ledger identity drift")
        if s["session_open"]:
            gap = wall() - s["last_wall"]
            if gap < 0: raise ValueError("clock moved backward")
            s["spent_seconds"] += gap
        s["session_open"] = True
        self.save()

    def save(self):
        now = self.clock()
        self.state["spent_seconds"] += max(0., now - self.last)
        self.last = now
        self.state["last_wall"] = self.wall()
        common.write_json(self.path, self.state)

    def close(self):
        self.state["session_open"] = False
        self.save()

    def boundary(self):
        self.save()
        if self.state["pending"] is not None:
            raise UnknownWork("unresolved physical batch; no replay")
        if self.state["spent_seconds"] >= self.c["seconds_cap"]:
            raise Exhausted("worker time ceiling")
        if (self.run/"STOP").exists() or (common.ROOT/"STOP").exists():
            raise Paused("safe capture checkpoint reached")

    def reserve(self, **amounts):
        for name, n in amounts.items():
            if name not in self.state["used"] or type(n) is not int or n < 0:
                raise ValueError("invalid resource reservation")
            if self.state["used"][name] + n > self.c["caps"][name]:
                raise Exhausted(name + " ceiling")
        for name,n in amounts.items():
            self.state["used"][name] += n
        self.save()

    def begin(self, key, cursor):
        if self.state["pending"] is not None or self.state["committed"][key] != cursor:
            raise UnknownWork("batch cursor/ledger mismatch")
        self.state["pending"] = dict(key=key, start=cursor, attempted=0)
        self.save()

    def control(self):
        p = self.state["pending"]
        if p is None or p["attempted"] >= 6:
            raise ValueError("bounded batch required")
        key = p["key"]
        if self.state["case_controls"][key] >= self.c["case_controls"][key]:
            raise Exhausted("case fixed-sequence ceiling")
        # Atomic persisted reservation includes unknown physical action identity.
        amounts = dict(controls=1, substeps=50, rendered_pairs=1)
        for name,n in amounts.items():
            if self.state["used"][name] + n > self.c["caps"][name]:
                raise Exhausted(name + " ceiling")
        for name,n in amounts.items():
            self.state["used"][name] += n
        self.state["case_controls"][key] += 1
        p["attempted"] += 1
        self.save()

    def committed(self, key, cursor):
        p = self.state["pending"]
        if p is None or p["key"] != key or p["start"] + p["attempted"] != cursor:
            raise UnknownWork("capture commit does not resolve reservation")
        self.state["committed"][key] = cursor
        self.state["pending"] = None
        self.save()

    def reconcile(self, cursor_for):
        p = self.state["pending"]
        if p is None: return
        cursor = cursor_for(p["key"])
        if cursor != p["start"] + p["attempted"] or p["attempted"] == 0:
            raise UnknownWork("uncommitted or unknown physical work retained; cannot re-execute")
        self.committed(p["key"], cursor)
