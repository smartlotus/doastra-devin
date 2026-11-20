# Private project artifacts

`DRIVE_INDEX.json` records stable file IDs, byte counts, digests and source receipts for the authorized Drive workflow. `DRIVE_CHECK_RECEIPT.json` records metadata checks with the existing project account. The A folder `doastra-ab-a-20261108` (`1XWBGBjWPqo_SyZlBAwtydT64SkxUn4am`) and 23 original objects were reachable at the migration capture. The 31,897-byte A diagnostic was read in full and rehashed. The other historical objects retain their original full-byte receipts. The [recovery overlay acceptance](RECOVERY_OVERLAY_DRIVE_ACCEPTANCE.json) records a complete byte readback of the new archive in the same private folder.

## Small-disk read-only reentry

Use GitHub repository access and Drive permission separately. Authorize the intended account through Google's supported login or the existing project-owned Colab/Drive runtime binding. Inject a fresh short-lived scoped Drive read access token into the Devin secret environment as `DOASTRA_DRIVE_READ_ACCESS_TOKEN`. `drive.readonly` is suitable for the metadata and small media probes. It must resolve the existing project object IDs. Do not copy the Windows DPAPI store, Colab/Kaggle browser sessions, named-pipe/ACL state, rclone configuration, refresh tokens, or signed URLs into the checkout or session prompt. Use Kaggle's private exact-version authorization separately. A Drive ID or GitHub read grant does not convey access to the underlying data.

```bash
python3 -B devin/evidence/check_drive.py --group a --check-folders
python3 -B devin/evidence/check_drive.py --group b
python3 -B devin/evidence/check_drive.py --group recovery
python3 -B devin/evidence/check_drive.py --file-id 1hV8rqX9mnlBmTF5mTi8csj4RBXLLj_X4 --small-readback
```

Default requests are HTTPS GETs limited to 16 KiB of metadata per object. The entry refuses redirect and prints bounded status. The explicit media option accepts one indexed file up to 64 KiB, checks both size and SHA-256, and streams no archive to local disk. If Drive exposes no SHA, metadata identity and size still report separately from any historical full-byte receipt. A 401, 403 or 404 calls for checking the exact account and grant before making decisions about the object. All migration-side access tests used the existing account; a Devin account grant must be verified in its session.

## Source bindings and placement

| Input | Exact recovery source | Working scope |
| --- | --- | --- |
| G05 teacher and native PushT assets | [A cloud policy](../../reports/ab_a/A02/CLOUD_STORAGE_POLICY.json), private Kaggle `lotus30/doastra-ab-a-g05-teacher-input-20261107-001/2`, and [Drive teacher archive receipt](../../reports/ab_a/A02/DRIVE_ARCHIVE_TEACHER_001.json). The original model SHA-256 is `db77f7246d85489a0c47b699c0926f8bc0855b3b60faa68bbf4ff8a884bc6a14`. | Mount the private Kaggle Dataset at the frozen version or stream from the indexed Drive object on the compute host. The teacher archive alone exceeds 1 GB. |
| B runtime, heads and replay inputs | The [sanitized B contract provenance](b_runtime/root_02/CONTRACT_PROVENANCE.json) records the exact source contract hash, private versioned Kaggle environment and head refs, and five private Drive inputs. [Independent audit](b_runtime/root_02/INDEPENDENT_AUDIT.json) binds an example of a completed root. | Original controller keeps writer until a recorded safe handoff. Reconcile the same session, output, costs and release evidence. Do not create a new endpoint to resume a functioning original guard. |
| B G03/G04 historical roots | [Exclusion evidence](../../reports/ab_b/B02b/near_goal_intervention/prospective/ADMISSION_EVIDENCE_001.md) · [conditional audit](../../reports/ab_b/B02b/near_goal_intervention/prospective/CONDITIONAL_EXCLUSION_001.json) | 50 reconstruction records support the conditional scope only. The original 50 physical states remain unknown. Joint-only observations eliminated zero of 8,400 comparisons. Preserve sealed validation and confirmation. |
| A result journals | [A2 evidence index](../../reports/ab_a_next/scoped_analysis_cpu_001/EVIDENCE_INDEX.json) and [diagnostic acceptance](../../reports/ab_a_next/commitment_diagnostic_cpu_001/ACCEPTANCE.json) | Eight original shards plus the accepted analysis and diagnostic total 273,106,418 verified bytes. Use the exact saved versions and keep archive and publisher work in the cloud. |
| ACT originals | [ACT062 acceptance](../../reports/three_lines_completion_20261104/act/continuation035/ACCEPTANCE062.json) and [historical cloud audit](../../reports/three_lines_completion_20261104/act/cloud_first/evidence043_054/BINDING.json) | The executable queue is closed at 382; two original UNKNOWNs remain. Old ACT043–054 local paths disappeared; the original private cloud CPU audit rehashed 1,886 files. Never replay an original UNKNOWN or treat the historical compact audit as an actual new trace. |
| SmolVLA paper inputs | [Restoration receipt](../../reports/three_lines_completion_20261104/act/recovery_20261107/RESTORED_SMOL054_PAPER_EVIDENCE.json), exact `lotus30/doastra-smol-t4-fp32-native-20261102-054` kernel 142916230 v1 | Recover only the listed bounded members and compare hashes. Keep heavyweight checkpoint/trajectory downloads off the Devin workspace. |
| Recovery draft's raw trajectories | The private [recovery NPZ overlay](#optional-recovery-npz-overlay) contains all 480 original files (52,489,308 bytes uncompressed) listed in `EXTERNAL_INPUTS.json`. | Run the compact audit in the clone. Retrieve the overlay into an authorized scratch workspace for the full raw audit. |
| S1 raw episodes | The old private project and 18 episode bundles bound in the original S1 audit. | The clone carries the S1 source hashes. A full raw audit requires an authorized mount or separately scoped retrieval of the original S1 records. |

Continue current project planning and Drive storage rather than constructing a new provider pipeline. Compute or cloud publisher produces a unique immutable archive against the frozen contract. The current Drive destination receives it using the existing cloud-to-cloud route. Audit full stored bytes and exact provider identity before the acceptance ledger changes. Return only reviewed small receipts, plots, metrics and hash manifests to Devin. Preserve the current destination, partial transfer/progress state and writer ownership over a restart.


## Optional recovery NPZ overlay

The private Drive object contains the 480 original NPZs required by the component-attainment paper. Drive returned all 50,133,419 compressed bytes and the calculated SHA-256 matched the sealed local archive. The clone carries the per-trajectory SHA-256 and byte counts in `EXTERNAL_INPUTS.json`, plus the compact receipts needed to reproduce the event table. Use the full overlay for the raw decoder. [Google Drive archive](https://drive.google.com/file/d/1RZF2AZUU768d9cm4wvyRmo8aSUG5ox3c/view) · [Full-byte acceptance](RECOVERY_OVERLAY_DRIVE_ACCEPTANCE.json)

In an authorized cloud workspace, download the object to a private scratch directory using the existing project account. Use a disposable copy of the evidence checkout, with NumPy available. Verify the downloaded archive before unpacking, and require the decoder to reproduce the receipt-linked results.

```bash
cd /path/to/disposable/evidence-checkout
archive=/private/scratch/doastra_recovery_npz_480_d1102e116259d4e9.tar.gz
printf '%s  %s\n' d1102e116259d4e942614e34ccd75ee2979a87e3f29e919c115f9b0cdc9cd3ef "$archive" | sha256sum -c - &&
  tar -xzf "$archive" &&
  python3 -B papers/20261031_component_attainment_rss2027/revision_20261118/reproduce_raw.py .
```

`reproduce_raw.py` writes `raw_audit.json` in the disposable copy. An authorized reader with the original project mounted can also build an offline overlay using `python3 -B devin/evidence/pack_recovery_npz.py /path/to/original/project /private/scratch/recovery-npz.tar.gz`. The packer checks the 480 original files against the pinned digests and caps the total uncompressed inputs at 64 MiB.

