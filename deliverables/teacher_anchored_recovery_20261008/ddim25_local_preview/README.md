# PushT Accelerated Simulation Preview - DDIM25

**What this is:** the frozen DDPM-100 teacher served through a 25-step
deterministic DDIM scheduler (NFE 25), measured at **3.89x** faster
wall-clock than the 100-step teacher on the same device and resets, keeping
home quality at **84%** with shifted macro **56%**
(teacher on the same resets: 62%).

**What this is NOT (read before using):**

- the registered 5pp quality gate was **not** passed: shifted macro loses
  6.0pp vs the teacher, concentrated in the +x and -y shift directions;
- **not** parameter compression - the weights are the full teacher;
- **not** a real-robot result and **not** a real-time-control certificate;
- quality numbers come from the G04 development window (5 conditions x 25
  fresh resets, paired teacher baseline) and nothing else.

## Contents

| file | purpose |
|---|---|
| `serving_config.json` | scheduler override + checkpoint path dependency (sha256-pinned) |
| `load_ddim25.py` | standalone loader: verify weights, apply the DDIM-25 override |
| `QUALITY_SPEED_TABLE.json` | per-condition success, teacher pairing, latency provenance |
| `record_failure_videos.py` | GPU-gated entry to record failure episodes (slot PENDING until run) |
| `MANIFEST.json` | file hashes + explicit missing/pending items |

## Quick start

```powershell
python load_ddim25.py --checkpoint <local teacher checkpoint dir>
```

The checkpoint is **not bundled**: no distributable bytes were ever received
for it, so serving requires the local path and verifies its sha256 first.
The loader reproduces the G04 serving path: same weights, same pre/post
processors and queues; the only delta is the scheduler override
(DDIM, 25 steps, eta 0, inherited cosine beta schedule and epsilon
prediction).

## Provenance

All numbers derive from the frozen G04 round:
`reports/deployment_direction_20261002/rev_004/G04_GATE_REPORT_DDIM25.json`,
protocol `G04-FEWSTEP-V2` (digest 9efc1be0...), run
`runs/g04_fewstep_9efc1be07c05/`. See `QUALITY_SPEED_TABLE.json` for the
full mapping.
