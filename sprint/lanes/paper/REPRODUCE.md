# REPRODUCE — rebuilding the manuscript and rerunning the experiments

Status: verified on a clean checkout of `main` @ `9e925ab` (2026-11-27). The
rebuilt `manuscript/main.pdf` is byte-identical to the committed PDF (27 pages,
482,204 bytes).

## 1. Rebuild every figure, table and number from a clean checkout

Requirements: Linux, Python 3.11+, a LaTeX installation with `latexmk` and the
`elsarticle` class (the class file and `elsarticle-num.bst` are vendored in
`manuscript/`, so a minimal TeX Live with latexmk suffices). No GPU, no network
access, no credentials.
The manuscript also uses the LaTeX packages `rotating` and `placeins`. As an
alternative to latexmk, `tectonic -X compile main.tex` in `manuscript/` builds
the PDF and fetches the packages it needs; the committed PDF was built that way.

```bash
git clone <this repo> && cd doastra-devin
git checkout main
python3 -B sprint/lanes/paper/build/build_all.py   # regenerates all numbers
bash sprint/lanes/paper/build/build.sh             # latexmk multi-pass build
```

What the first step does (all deterministic, CPU-only):

- Reads the accepted experiment summaries under `sprint/data/` (the
  evidence packages P1–P8, S1–S7 as accepted on `main`) plus the frozen
  run-record extracts under `sprint/lanes/paper/build/`.
- Computes every reported number through `sprint/lib/goalmetrics.py` —
  no metric is reimplemented in the paper build.
- Rewrites `manuscript/numbers.json`, every file under `manuscript/tables/`
  and every figure under `manuscript/figs/` (vector PDFs generated from the
  run data; no bitmaps copied from experiment packages).
- Writes `build/data_manifest.json` mapping each manuscript artifact to the
  evidence files and package hashes it derives from.

The second step runs latexmk multi-pass over `manuscript/main.tex`. First-pass
undefined-reference warnings are expected and resolve on later passes; check
the tail of `manuscript/main.log` — the final pass must show zero undefined
references.

The Robotica (Cambridge) version is derived from the same source rather than
maintained by hand: run `python3 -B sprint/lanes/paper/build/make_robotica.py`
to regenerate `robotica/main.tex`, then run `tectonic -X compile main.tex` in
`sprint/lanes/paper/robotica/`. The generator is also run by `build/build.sh`
immediately after `build_all.py`.

Every number in the PDF is a `\macro` defined from `numbers.json`; the
manuscript source contains no hand-typed result values. `sprint/tools/accept.py
--package W3` checks this and the claims cross-reference (`claims.csv`).

## 2. Rerun entry points and estimated cost per experiment

All analysis metrics route through `sprint/lib/goalmetrics.py`. Training and
evaluation entry points live in the respective evidence lanes; each accepted
package directory under `sprint/lanes/<lane>/` contains its exact runner
scripts and the rows it produced. Summary of what rerunning entails (per the
compute history recorded on control PR #10):

| Evidence | Content | Entry point | Rerun cost (approx.) |
|---|---|---|---|
| Arm diagnosis (S3/S6 family) | ACT controlled baseline, outcome decomposition at 0/20/40 mm | `sprint/lanes/arm/` training + evaluation scripts, CPU-evaluable (osmesa) | training 40k steps/seed ≈ hours-scale on free Kaggle T4 or small cloud GPU; CPU eval ≈ 125 s/episode-row, parallelisable |
| Arm remedy (S6 DIV arm) | varied-goal demonstrations, equal budget | same lane | same order; 3 seeds |
| Arm DP policies (S7) | Diffusion-policy arms | same lane | 40k steps/seed, GPU |
| PushT matched-range remedy (P7) | image+state consistent translation, EQ14/INV14 arms | `sprint/lanes/pub/` training kernels | ≈ 57 GPU·h training + ≈ 20 GPU·h evaluation on free-tier T4 (1.5–2 weeks wall-clock), or ≈ $6 on a single MI300X-class instance as actually executed |
| PushT amplitude scan (P8), off-the-shelf probes (P3b) | public checkpoints, no training | `sprint/lanes/pub/` evaluation kernels | ≈ 6 GPU·h |
| Wide-range conditions (P5) | legacy accepted evidence | archived rows in `sprint/data/` | evaluation only |

Free-tier path actually used: Kaggle notebooks (T4, ~30–45 GPU·h/week quota)
for small GPU training and CPU evaluation; a single AMD MI300X instance was
used briefly for the P7 training burst (≈ $6 against promotional credit). No
paid compute is required to reproduce any figure in the paper if spread over
multiple weeks of free quota; the tightest single cost is the P7/P8 evaluation
suite.

## 3. Provenance and immutability

- `build/data_manifest.json` pins the SHA-256 of every evidence file the
  manuscript depends on (`numbers.json` carries `pack_sha256`).
- `claims.csv` maps every quantitative claim in the manuscript to its evidence
  file and the recomputation path; the red-team review (RT1) recomputes
  against it.
- The pilot evidence appendix (S1-era studies) is clearly separated from the
  controlled main evidence; do not mix their numbers.

## 4. Known non-determinism

The paper build is content-deterministic: all numbers, tables and figure
content regenerate identically (verified on a clean checkout). The figure
PDFs and the final `main.pdf` embed creation timestamps in their metadata,
so exact bytes differ between builds run at different times; a same-session
rebuild reproduced the committed PDF byte-for-byte (27 pages). Retraining
the policies is seed-controlled but hardware-dependent; the paper discloses that
one model was trained on Kaggle and others on AMD/Colab instances, with a
2,597/2,700 first-hit agreement check of the control arm across hardware.
