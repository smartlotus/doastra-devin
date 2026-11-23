"""Which work packages may start now? (deterministic; used by the coordinator)

    python3 -B sprint/tools/next.py --accepted E1,P1 [--in-flight E2,P2] [--blocked S1]

Prints JSON: packages whose dependencies are all accepted and that are neither accepted,
in flight nor blocked; the session lane that executes each; and whether the sprint is done.
"""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def plan(accepted, in_flight=(), blocked=(), pipeline=None):
    pipeline = pipeline or json.loads((ROOT / "sprint/pipeline.json").read_text())
    packages = pipeline["packages"]
    known = {p["id"] for p in packages}
    unknown = sorted((set(accepted) | set(in_flight) | set(blocked)) - known)
    if unknown:
        raise SystemExit(f"unknown package ids: {unknown}")
    accepted, busy = set(accepted), set(in_flight) | set(blocked)
    busy_executors = {p.get("executor", p["lane"]) for p in packages if p["id"] in set(in_flight)}
    ready = []
    for p in packages:
        executor = p.get("executor", p["lane"])
        if p.get("deferred") or p["id"] in accepted or p["id"] in busy or executor in busy_executors:
            continue
        if all(dep in accepted for dep in p["deps"]):
            ready.append({"id": p["id"], "lane": p["lane"], "executor": executor,
                          "colab_cap": p.get("colab_cap", 0), "usd_cap": p.get("usd_cap", 0),
                          "gate": (p.get("gate") or {}).get("name")})
            busy_executors.add(executor)  # one package per session at a time
    final = [p["id"] for p in packages if p.get("final")]
    done = bool(final) and all(f in accepted for f in final)
    remaining = [p["id"] for p in packages if p["id"] not in accepted]
    return {"ready": ready, "done": done, "remaining": remaining,
            "stalled": not done and not ready and not in_flight}


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    for name in ("accepted", "in-flight", "blocked"):
        parser.add_argument(f"--{name}", default="")
    args = parser.parse_args()
    split = lambda text: [x for x in text.split(",") if x]  # noqa: E731
    print(json.dumps(plan(split(args.accepted), split(args.in_flight), split(args.blocked)), indent=1))


if __name__ == "__main__":
    main()
