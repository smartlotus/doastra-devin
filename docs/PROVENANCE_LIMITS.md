# Provenance limits: evidence that git cannot supply

Recorded 2026-09-28. This is the project's standing record of **bound source hashes whose bytes are
not in version control**, so that no later agent treats a recorded digest as reproducible. It is an
evidence boundary, not a to-do list, and it authorises nothing.

## The rule

`protocol_digest()` binds `sha256` of **working-tree bytes**
(`research/generalization/visual_shift_pilot.py:162`, `research/generalization/visual_shift_v3.py:234`).
If a recorded hash matches no committed byte form of that path, the source version that produced the
number is **inaccessible evidence**: the run record remains valid as a record, but nothing about
*that source's behaviour* can be proven, re-run or re-audited. State it as inaccessible; do not infer
from a later version of the file, and do not "restore" it by editing the digest, the threshold or the
manifest.

## Case A — `src/spatial/student_train.py` at `0d303a997143863b…` (unrecoverable)

235 manifests, including the N9 lineage and the models recorded at 32–35 % home success, bind this
digest. All refs were searched in both LF and CRLF byte forms; four reachable variants exist, none of
them this one. Already adjudicated as **B1** in
`reports/l1_contract_audit_20260928T1947Z/CONTRACT_AUDIT.md`, and carried as a constraint in
`plans/20260928_v02_staged/02_CURRENT_ASSIGNMENT_AFTER_AUDIT.md` ("Historical source hash 0d303a99...
was not recovered by Stage01... Do not reopen the entire N9/S1 history or assume they share the
defect"). Those runs were made against uncommitted working trees.

## Case B — `research/generalization/visual_shift_v3.py` at `04c18d5ad3796d1650a1…` (NEW, unrecoverable)

`reports/l1_repair_20260928T1321Z/NEXT_RUN_SPEC_DRAFT.json` → `source_hashes` records this digest for
that path. Verification performed here against **every** commit reachable from `--all` (335 commits):
the path has only **2** committed byte forms, `18606b8e7bbc…` (current) and its CRLF variant;
neither equals the recorded value.

```
git rev-list --all | ForEach-Object {
  git cat-file -e "$_:research/generalization/visual_shift_v3.py" 2>$null
  if ($LASTEXITCODE -eq 0) { git cat-file blob "$_:research/generalization/visual_shift_v3.py" }
} | Sort-Object -Unique          # then hash each distinct form
```

**Bounded severity — read before quoting this.** The record that carries it is a **superseded draft
spec** (`NEXT_RUN_SPEC_DRAFT.json`), not a launched identity. The two identities that matter are
recoverable:

* V3 prepare identity `554a84961a4d` binds `18606b8e7bbc…`, which **is** the committed file;
* the live run `bba838ac665e` binds 13 sources via `reports/l1_visual_shift/binding/SOURCE_HASHES.json`,
  and **all 13 match the current working tree**; recomputing its digest from
  `reports/l1_visual_shift/binding/BINDING_MANIFEST.json` + that config yields `bba838ac665e` exactly.

So Case B costs us the ability to re-derive one discarded draft's numbers — not the current campaign.

## Case C — identity is byte-form sensitive, and a clone changes it (unapplied)

`core.autocrlf = true` and **zero tracked `.gitattributes`**. `git cat-file --filters` (which is what
`git checkout` writes) was compared against every recorded hash:

| Identity | bound sources | reproduced by a fresh clone |
|---|---|---|
| `bba838ac665e` (live L1 run) | 13 | **4** |
| `554a84961a4d` (V3 prepare) | 14 | **1** |

Broadly: **all 272 tracked `.py`** have blob bytes ≠ `git checkout` bytes under `autocrlf=true`
(every LF-stored text blob is rewritten to CRLF), and **all 135 tracked launchers (123 `.bat` + 12
`.ps1`) have zero CR bytes in their committed blobs** — they only work because the checkout rewrites
them. (Count these with `git ls-files -z`: the line-based form drops **99 of the 123** `.bat` files,
because Git C-quote-escapes the Chinese-named ones and `*.bat` no longer ends the line. A first pass
here undercounted 135 launchers as 36.) Two aggravating
facts: `src/spatial/student_train.py`'s recorded hash is the **CRLF** form while the git blob is LF
(`3990e28b3e…` on disk vs `e6f6383cbb…` in the object store), so hashes only reproduce when the reader
happens to have `autocrlf=true`; and the `.bat`/`.ps1` blobs carry **no CR bytes at all**, while
`tests/test_bat_launchers.py:1-6` documents that bare-LF launchers caused the 2026-09-19
`'aunch' is not recognized` failure — a clone with `autocrlf=false` reproduces that bug straight out
of the repository.

Consequence if unaddressed: a fresh clone computes a *different* digest, so it opens a new run
directory instead of resuming, and existing gates no longer line up. This looks like broken code and
is not.

Three remediation options, **none applied**, are recorded in
`reports/l1_visual_shift_v3_readiness_20260928T142507Z/READINESS.md` (that directory was untracked as
of this writing); its recommendation is to bind `git hash-object` of the `HEAD` blob as primary
identity and keep the disk fingerprint secondary, because that preserves history while making
identity portable. Adding `.gitattributes` repo-wide rewrites the checkout byte form and therefore
**moves every existing identity**, which is why it is a user/planner decision and not a cleanup.
Before any change, the per-run bound byte form must be inventoried, not assumed.

## Do not claim

* that any historical number behind `0d303a99…` or `04c18d5ad3…` is reproducible from the repository;
* that a fresh clone reproduces an existing run identity (measured: it does not, Case C);
* that GitHub holds experiment disaster recovery — per
  [the project versioning policy](../.agents/skills/doastra-research/references/versioning.md), code
  backup is not checkpoint backup (Case: 0 tracked checkpoints, 74.4 GB on disk, see
  [HANDOFF_ENVIRONMENT.md](HANDOFF_ENVIRONMENT.md) §2).
