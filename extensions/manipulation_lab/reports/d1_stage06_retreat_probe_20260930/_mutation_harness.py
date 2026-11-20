"""Mutation check for the Stage06 retreat-conditional probe tests.

Each defect is applied to a copy of the probe; the suite is re-imported fresh per mutant. A surviving
mutant is reported, not hidden, and an equivalent mutant is labelled as such.
"""
import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest

LAB = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(LAB / "src"))
SOURCE = (LAB / "scripts/d1_retreat_conditional_probe_20260930.py").read_text(encoding="utf-8")

MUTATIONS = [
    ("select descending windows as retreat anchors",
     "rows = rows[means > 0] if upward else rows[means < 0]",
     "rows = rows[means < 0] if upward else rows[means > 0]"),
    ("let an anchor run past the last full action horizon",
     "hi = min(hi, steps - horizon)", "hi = min(hi, steps - 1)"),
    ("ignore the per-episode anchor cap",
     "min(limit, int(rows.size))", "int(rows.size)"),
    ("accept any state width instead of six channels",
     "if state.shape != (6,):", "if False:"),
    ("serve the six state channels without the goal reference",
     'batch = {"observation.state": np.concatenate([state,\n'
     '                                                  np.asarray(episode["initial_goal"], dtype=np.float32)]),',
     'batch = {"observation.state": state,'),
    ("count a descending prediction as retreat agreement",
     'float(np.mean([row["predicted_dz_mean"] > 0 for row in retreat])), 4),',
     'float(np.mean([row["predicted_dz_mean"] < 0 for row in retreat])), 4),'),
    ("count an ascending prediction as control agreement",
     'float(np.mean([row["predicted_dz_mean"] < 0 for row in control])), 4),',
     'float(np.mean([row["predicted_dz_mean"] > 0 for row in control])), 4),'),
    ("treat a technical stop as an ordinary read",
     '    if technical:\n        return "E", {"reason": technical}',
     '    if False:\n        return "E", {"reason": technical}'),
    ("let a missing policy become a smaller majority",
     "if len(held) != 5:", "if len(held) > 5:"),
    ("require only 3 of 5 passing controls",
     "if len(control) < MAJORITY_STRONG:", "if len(control) < MAJORITY:"),
    ("declare H1 at 3 of 5 instead of 4 of 5",
     "if high >= MAJORITY_STRONG:", "if high >= MAJORITY:"),
    ("declare H2 at 2 of 5 instead of 3 of 5",
     "if low >= MAJORITY:", "if low >= 2:"),
    ("lose the memorisation branch",
     "if memorised and low >= MAJORITY:", "if False and low >= MAJORITY:"),
    ("loosen the builder-equivalence tolerance so drift passes",
     "if worst > 1e-5:", "if worst > 10.0:"),
    ("never honour the compute budget",
     "if budget.expired():", "if False:"),
    ("forget to denormalise the predicted action",
     'raw = raw * np.asarray(stats["action"]["std"]) + np.asarray(stats["action"]["mean"])',
     "raw = raw * 1.0 + 0.0"),
    ("run without the chartered cell bound",
     'if cells["cells_total_at_5_policies"] > MAX_CELLS:', "if False:"),
    ("keep the served-batch key-set guard from ever firing",
     'if set(batch) != {"observation.state", FEATURES[1], FEATURES[2]}:', "if False:"),
]

EQUIVALENT = [
    ("drop the explicit zero-limit guard",
     "if limit <= 0 or rows.size == 0:", "if rows.size == 0:",
     "min(limit, rows.size) already yields an empty linspace for limit 0, so behaviour is identical"),
]


def load(text, name):
    holder = tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8")
    holder.write(text)
    holder.close()
    module_spec = importlib.util.spec_from_file_location(name, holder.name)
    module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(module)
    Path(holder.name).unlink(missing_ok=True)
    return module


counter = iter(range(1, 10_000))


def fresh_tests():
    name = f"d1_probe_tests_{next(counter)}"
    module_spec = importlib.util.spec_from_file_location(
        name, str(LAB / "tests/test_d1_retreat_conditional_probe.py"))
    module = importlib.util.module_from_spec(module_spec)
    sys.modules[name] = module
    module_spec.loader.exec_module(module)
    return module, unittest.defaultTestLoader.loadTestsFromModule(module)


quiet = open("NUL", "w")
tests, suite = fresh_tests()
baseline = unittest.TextTestRunner(verbosity=0, stream=quiet).run(suite)
print(f"baseline: ran={baseline.testsRun} failures={len(baseline.failures)} "
      f"errors={len(baseline.errors)} skipped={len(baseline.skipped)}")
if baseline.failures or baseline.errors:
    for case, text in baseline.failures + baseline.errors:
        print(case.id(), text.splitlines()[-1])
    raise SystemExit("the suite is not green before mutation testing")

survivors, absent = [], []
for label, find, replace in MUTATIONS:
    hits = SOURCE.count(find)
    if hits != 1:
        absent.append(f"{label} (occurrences={hits})")
        print(f"  PATTERN-PROBLEM {label}: {hits} matches")
        continue
    tests, suite = fresh_tests()
    tests.probe = load(SOURCE.replace(find, replace, 1), "mutant")
    result = unittest.TextTestRunner(verbosity=0, stream=quiet).run(suite)
    caught = sorted({case.id().rsplit(".", 1)[-1] for case, _ in result.failures + result.errors})
    print(f"  {'CAUGHT   ' if caught else 'SURVIVED '} {label}  [{len(caught)}] "
          f"{', '.join(caught[:3])}")
    if not caught:
        survivors.append(label)

for label, find, replace, note in EQUIVALENT:
    hits = SOURCE.count(find)
    if hits != 1:
        absent.append(f"{label} (occurrences={hits})")
        continue
    tests, suite = fresh_tests()
    tests.probe = load(SOURCE.replace(find, replace, 1), "mutant")
    result = unittest.TextTestRunner(verbosity=0, stream=quiet).run(suite)
    caught = sorted({case.id().rsplit(".", 1)[-1] for case, _ in result.failures + result.errors})
    print(f"  {'CAUGHT   ' if caught else 'EQUIVALENT'} {label}  [{len(caught)}] {note}")
    if caught:
        print("    note claimed equivalence but the suite bit it anyway")

print("\nsurviving mutants:", survivors or "none")
print("unapplied patterns:", absent or "none")
raise SystemExit(1 if (survivors or absent) else 0)
