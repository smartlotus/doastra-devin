# S1 manuscript claims offline audit (lane: act)

Base: `6fb1dc28ce0cda407bce5dbf9a708f285e0db7ad` + `2b6261a` (ACT ledger audit).
Branch: `codex/devin-act`. Scope: `devin/work/act/` only. Read-only; no provider, GPU, Drive or replay. Original 25,500 episode JSONs are **not** in this checkout; the audit reproduces claims from the vendored compact evidence (`evidence/source_audit.json`, `quoted_values.json`, `verification.json`, `tables/*.csv`).

Reproduce (Python 3.11+, stdlib only):

```bash
python3 -B devin/work/act/audit_s1_claims.py   # writes audit_s1_claims.json, exit 0 = PASS
```

## Result: PASS — 81/81 checks

### Aggregates reproduced from `source_audit.json` (18 nodes)

| Group | Nodes | Records | Valid | Successes |
|---|---:|---:|---:|---:|
| local_confirmation | 1 | 900 | 900 | 468 |
| student nine-run eval | 9 | 23,400 | 23,112 | 3,724 |
| diffusion recipe (n8b) | 8 | 1,200 | 1,184 | 98 |
| **Total** | 18 | **25,500** | **25,196** | **4,290** |

Totals match `verification.json` (record_count 25,500; source_files_checked 55 = `input_hashes` entries; quantitative_template_fields 19 = `quoted_values.json` entries). Student exclusions: 288 initial-success rows, giving 23,112 valid.

### Student study recomputed from `student_records.csv` (23,400 rows)

- Per-node records/valid/successes match all 9 audit nodes exactly (2,600 / 2,568 / per-node successes).
- Pooled valid successes: **A0 2,133/11,556**, **A2 1,591/11,556** — matches manuscript and `quoted_values`.
- 18 variant cells of 1,300 rows each = 13 goal locations × 100 reset seeds.
- Region macro rates (condition-macro means over each region's conditions) reproduce all 72 `student_regions.csv` rows; means/SDs over 3 training seeds reproduce all 24 `student_summary.csv` rows.
- The 8 quoted regional percentages (33.33/23.81/26.19/16.67 home; 10.96/10.71/8.78/8.61 extra30) match.

### Contrast tests recomputed with the manuscript's own formula

`P = min[1, 2·Σ_{k≤min(g,l)} C(g+l,k)/2^(g+l)]`, Holm within each registered family:

- Local family (3 planned contrasts): exact P and Holm P reproduce 1.1008055578187737e-11 → 3.302416673456321e-11, 2.7168525665310916e-08 → 5.433705133062183e-08, 3.069470155465659e-04 → 3.069470155465659e-04. Difference_pp 48/41/28 confirmed.
- Diffusion family (4 seeds): all four exact P and Holm P values reproduce, including the unresolved seed 4301 (P = 0.0922852, unchanged by Holm).
- `local_contrasts.csv` and `diffusion_recipes.csv` rows equal the audit JSON fields; diffusion node successes equal the contrast short/long counts per seed.
- Recipe pooled percentages 3.21% / 13.34% / +10.14 pp reproduce (19/592, 79/592, 60/592).

### Remaining claims verified

- Local confirmation cells (79/74/83, 22/29/70, 13/35/63) sum to 468/900 and match the manuscript text.
- Execution modes: 7 of 9 models favour A0; `random/303` and `stratified/303` favour A2 — the manuscript calls `stratified` **"balanced"** (naming equivalence verified, not a discrepancy).
- Checkpoint selection: 5 × step-3000, 2 × step-4000, 2 × step-2000; all nine runs completed 5,000 updates.
- Manuscript text spot checks: every rendered quantitative claim audited is present verbatim, including "23,400 records and 23,112 valid outcomes after 288", the adjusted P string, and the four Table 1 recipe rows.

### Claims recorded but not recomputable in this clone

- 248-attempt expert collection split (172/38/38) and 243 accepted trajectories.
- Composition of the 40-trajectory pool and per-student 20-trajectory selections.
- The 55 `input_hashes` (original Windows run-path hashes; original files not vendored — only count and 64-hex shape verified).

These require the original project mount or an authorized artifact binding; flagging keeps them honest, not failed.

### Claims separation preserved

- **S1** (this paper, 2026-09-22): local confirmation + nine-student study + four diffusion recipe pairs. McNemar/Holm tests are S1's own pre-registered family — closed.
- **Later ACT comparison** (`papers/20261105_strong_model_comparison`): 384-unit contract, descriptive only — the two original UNKNOWNs block registered confirmation (see `AUDIT.md`).
- **L1** (active program): separate owner, contract and lineage; no S1/ACT counts reused as L1 evidence.

Source drafts untouched.
