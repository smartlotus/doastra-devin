"""Engineering smoke test for the N2 evaluation path: one model, five locations,
one seed. Measures peak worker RSS so the parallel worker count can be sized on
evidence rather than guesswork. Not part of the formal diagnostic."""
import sys, threading, time
sys.path.insert(0, "src")
import psutil
from pathlib import Path
import n2_diagnostic as n2
from spatial.student_eval import evaluate

proc = psutil.Process()
peak = {"rss": 0.0}
stop = threading.Event()


def watch():
    while not stop.is_set():
        try:
            peak["rss"] = max(peak["rss"], proc.memory_info().rss / 2**30)
        except Exception:
            pass
        time.sleep(0.5)


threading.Thread(target=watch, daemon=True).start()

table = n2.model_table()
m = table[0]  # current_support_101, selected
run = Path("runs/n2_smoke_memory")
print(f"smoke: {m['stem']} selected={m['selected_step']}", flush=True)
t0 = time.time()
gate = evaluate(run, m["selected"], n2.catalog(), ["act_a0"], 99900, 1,
                max_steps=1000, hours=0.5)
stop.set()
print(f"episodes done: {gate['observed']}, wall {time.time()-t0:.0f}s", flush=True)
print(f"peak worker RSS: {peak['rss']:.2f} GiB", flush=True)
