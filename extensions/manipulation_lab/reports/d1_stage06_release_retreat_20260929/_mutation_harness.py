"""Mutation check for the release-and-withdraw scorer tests (v2 instrument).

For each deliberate defect the suite must go red. A mutation nobody caught means the matching assertion
is decorative, so this run is the evidence that the tests carry weight.
"""
import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest

LAB = Path("C:/Users/28389/Desktop/doastraforgpt/extensions/manipulation_lab")
sys.path.insert(0, str(LAB / "src"))
SCORER = LAB / "scripts/d1_release_retreat_scorer_20260929.py"
SOURCE = SCORER.read_text(encoding="utf-8")

PLANAR = ("planar = np.hypot(object_pose[:, 0] - goal_pose[:, 0],\n"
          "                       object_pose[:, 1] - goal_pose[:, 1]) <= spec.place_tolerance")
RETREAT = "retreat = gap >= spec.retreat_distance"
METRIC_BRANCH = "if best[2] >= required_stable_steps:"

MUTATIONS = [
    ("score without the recorded trace checksum",
     'if file_hash(trace_path) != receipt.get("trace_sha256"):', "if False:"),
    ("accept a receipt that contradicts the trace",
     'if bool(tracker.success) != bool(receipt["success"]) or bool(tracker.lifted) != bool(receipt["lifted"]):',
     "if False:"),
    ("accept an episode from a different evaluation identity",
     'if receipt.get("identity") != manifest["identity_hash"]:', "if False:"),
    ("accept a manifest whose identity hash does not match its identity",
     'if digest_mismatch(identity, manifest.get("identity_hash")):', "if False:"),
    ("accept a run whose episode set differs from its manifest",
     'if {directory.name for directory in episodes} != expected_jobs:', "if False:"),
    ("ignore the trace shape contract",
     'if blob["action"].shape != (steps, 4) or blob["observation.state"].shape != (steps + 1, 6):',
     "if False:"),
    ("ignore a trace missing a predicate input",
     'if set(blob.files) < {"action", "phase", "time", "observation.state",\n'
     '                              *Truth.__dataclass_fields__}:', "if False:"),
    ("ignore the time-base contract",
     'if not np.allclose(blob["time"], np.arange(steps + 1) / spec.control_hz, rtol=0, atol=1e-12):',
     "if False:"),
    ("ignore which checkpoint a run was evaluated from",
     'if expected_checkpoint and Path(str(identity["checkpoint_path"])) != Path(expected_checkpoint):',
     "if False:"),
    ("ignore which learner produced a run",
     'if expected_training_identity and identity.get("training_identity") != expected_training_identity:',
     "if False:"),
    ("score a placement that never lifted the cube",
     "_runs(conjunction & lifted_before, steps)", "_runs(conjunction, steps)"),
    ("treat withdrawal as always satisfied", RETREAT, "retreat = np.ones(steps + 1, dtype=bool)"),
    ("treat withdrawal as never satisfied", RETREAT, "retreat = np.zeros(steps + 1, dtype=bool)"),
    ("treat goal tolerance as always satisfied", PLANAR, "planar = np.ones(steps + 1, dtype=bool)"),
    ("treat any speed as quiet",
     "stable = (linear <= spec.max_linear_speed) & (angular <= spec.max_angular_speed)",
     "stable = np.ones(steps + 1, dtype=bool)"),
    ("blame the FIRST attempt instead of the best stretch",
     "best = max(runs, key=lambda item: (item[2], -item[0])) if runs else None",
     "best = runs[0] if runs else None"),
    ("call every attempt metric-sensitive", METRIC_BRANCH, "if True:"),
    ("call no attempt metric-sensitive", METRIC_BRANCH, "if False:"),
    ("require one settled row instead of the endpoint's five",
     "required_stable_steps = math.ceil(spec.stable_seconds * spec.control_hz)",
     "required_stable_steps = 1"),
    ("require one hundred settled rows",
     "required_stable_steps = math.ceil(spec.stable_seconds * spec.control_hz)",
     "required_stable_steps = 100"),
    ("lose the trace-end censoring branch", "elif best[1] >= steps:", "elif False:"),
    ("demote a knock-down during regrasp to a placement loss",
     'elif "released" in caused:', "elif False:"),
    ("pool episodes instead of clustering by policy",
     'policies[result["evaluation_run"]] = {', 'policies["pooled"] = {'),
    ("drop three classes from the roll-up vocabulary",
     'counted = [name for name in CLASSIFICATIONS if name not in ("SUCCESS", "NO_OPPORTUNITY")]',
     'counted = ["BEHAVIOURAL_RECONTACT", "METRIC_SENSITIVE_CANDIDATE", "PLACEMENT_NOT_SUSTAINED"]'),
    ("pool an unknown classification instead of refusing",
     'if row["classification"] not in CLASSIFICATIONS:', "if False:"),
    ("count successes as refused placements in the roll-up",
     'opportunities = [row for result in results for row in result["episodes"]\n'
     '                     if row["classification"] not in ("NO_OPPORTUNITY", "SUCCESS")]',
     'opportunities = [row for result in results for row in result["episodes"]\n'
     '                     if row["classification"] != "NO_OPPORTUNITY"]'),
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


def fresh_tests():
    """A clean import of the test module per mutant; unittest suites are not safe to re-run here."""
    name = f"d1_scorer_tests_{next(counter)}"
    module_spec = importlib.util.spec_from_file_location(
        name, str(LAB / "tests/test_d1_release_retreat_scorer.py"))
    module = importlib.util.module_from_spec(module_spec)
    sys.modules[name] = module
    module_spec.loader.exec_module(module)
    return module, unittest.defaultTestLoader.loadTestsFromModule(module)


counter = iter(range(1, 10_000))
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
    if SOURCE.count(find) != 1:
        absent.append(f"{label} (occurrences={SOURCE.count(find)})")
        print(f"  PATTERN-PROBLEM {label}: found {SOURCE.count(find)} times, mutation skipped")
        continue
    tests, suite = fresh_tests()
    tests.scorer = load(SOURCE.replace(find, replace, 1), "mutant")
    result = unittest.TextTestRunner(verbosity=0, stream=quiet).run(suite)
    caught = sorted({case.id().rsplit(".", 1)[-1] for case, _ in result.failures + result.errors})
    print(f"  {'CAUGHT   ' if caught else 'SURVIVED '} {label}  [{len(caught)}] "
          f"{', '.join(caught[:3])}")
    if not caught:
        survivors.append(label)

print("\nsurviving mutations:", survivors or "none")
print("unapplied patterns:", absent or "none")
raise SystemExit(1 if (survivors or absent) else 0)
