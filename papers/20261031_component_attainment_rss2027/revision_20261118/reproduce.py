"""Rebuild both revision figures and the numerical tables from scalar events."""
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

out = Path(__file__).resolve().parent
source = out.parent / "numerical" / "temporal_events.csv"
with source.open(encoding="utf-8", newline="") as stream:
    rows = [r for r in csv.DictReader(stream) if r["study"] in ("F3", "Step4")]
assert len(rows) == 480
arms = ["baseline_h6", "baseline_h1", "baseline_te"]
categories = ["joint_success", "both_unsynchronized", "position_only", "yaw_only", "neither_reached"]
labels = ["Joint success", "Both separately", "Position only", "Yaw only", "Neither"]
groups = defaultdict(dict)
counts = defaultdict(Counter)
identity = defaultdict(set)
stops = Counter()
for r in rows:
    key = r["study"], r["model"], r["root"]
    arm = r["arm"]
    assert arm not in groups[key] and r["valid"] == "1"
    assert r["position_initial"] == r["yaw_initial"] == r["initial_success"] == "0"
    assert int(r["controls"]) + 1 == int(r["saved_states"])
    p, y, j = [int(r[field]) for field in ("position_ever", "yaw_ever", "joint_ever")]
    category = categories[0 if j else 1 if p and y else 2 if p else 3 if y else 4]
    assert category == r["category"] and str(j) == r["receipt_success"] == r["joint_terminal"]
    if j:
        assert int(r["first_joint_index"]) == int(r["controls"]) < 1000
    else:
        assert r["first_joint_index"] == "" and int(r["controls"]) == 1000
    stops["first_joint_hit" if j else "horizon"] += 1
    identity[r["study"], r["root"]].add((r["initial_state_sha256"], r["saved_initial_fields_sha256"]))
    groups[key][arm] = category
    counts[key[:2] + (arm,)][category] += 1

assert len(identity) == 80 and all(len(v) == 1 for v in identity.values())
assert len(groups) == 160 and all(set(v) == set(arms) for v in groups.values())
cells = sorted({key[:2] for key in groups})
destinations = defaultdict(Counter)
for (study, head, root), outcomes in groups.items():
    if outcomes[arms[0]] == categories[0]:
        destinations[study, head][outcomes[arms[1]]] += 1

def plot(filename, groups_to_plot, row_labels, title):
    colors = ["#165d70", "#669bad", "#bd8734", "#b88394", "#d5d9d9"]
    values = np.array([[group[k] for k in categories] for group in groups_to_plot])
    fig, ax = plt.subplots(figsize=(9, 1.9 + .38 * len(row_labels)))
    left = np.zeros(len(values), dtype=int)
    for label, color, column in zip(labels, colors, values.T):
        ax.barh(row_labels, column, left=left, color=color, label=label)
        for i, n in enumerate(column):
            if n:
                ax.text(left[i]+n/2, i, str(n), ha="center", va="center",
                        color="white" if label == labels[0] else "black", fontsize=9)
        left += column
    ax.invert_yaxis()
    ax.set(xlabel="Head–root pairs", title=title)
    ax.legend(loc="upper center", bbox_to_anchor=(.5,-.18), ncol=5, frameon=False)
    fig.tight_layout()
    fig.savefig(out / filename, dpi=180, bbox_inches="tight")
    plt.close(fig)

names = ["Pool A · head A", "Pool A · head B", "Pool B · head A", "Pool B · head B"]
series = [counts[c + (a,)] for c in cells for a in arms]
assert len(cells) == 4 and all(sum(s.values()) == 40 for s in series)
plot("attainment.png", series, [f"{n} / {a}" for n in names for a in ("H6","H1","TE")],
     "Attainment at the recorded stopping time")
plot("paired_transitions.png", [destinations[c] for c in cells], names,
     "What happened under H1 to episodes that succeeded under H6?")
result = dict(input_sha256=hashlib.sha256(source.read_bytes()).hexdigest(), records=len(rows),
              physical_roots=len(identity), head_root_pairs=len(groups), initially_met=0,
              stops=stops, categories=categories, outcomes={" ".join(k): v for k,v in counts.items()},
              h6_success_to_h1={" ".join(k): destinations[k] for k in cells})
(out / "audit.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
