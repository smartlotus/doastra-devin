# Audited anonymous publication revision

Current source: `manuscript.tex`; reading copy: `manuscript.pdf`. Original submission files and October9 reviewed artifacts remain preserved. This draft has 8 US Letter pages in official IEEE double columns. It includes the original800 outcomes,later100 DDIM25 and200 frozen-R3M outcomes,with explicit retained-pool and recipe-level limits.

## Rebuild and numerical reproduction

Use Python with NumPy,matplotlib,pypdf and PyTorch for the local saved-evidence/build scripts:

```
python -B audit_robot_prior.py
python -B build_revision.py --tectonic PATH_TO_TECTONIC
python -B export_review_package.py
python -B review_data/reproduce_statistics.py
python -B export_review_package.py
python -B verify_review_package.py
```

This host uses `C:/Users/28389/anaconda3/python.exe` and project-contained Tectonic0.17.0 at `tmp/paper_toolchain/tectonic/tectonic.exe`. No global environment is modified. Source audits require the pinned project runs/models; they do not launch experiments. Raw experiment sources remain frozen. To reproduce only statistics,extract `anonymous_review_data.zip` and run its script with Python/NumPy; no private repository,models,simulator or network are required.

## Evidence and current boundary

`EVIDENCE_AUDIT.json`,`CORRECTION_AUDIT.json`,`SAMPLER_AUDIT.json` and `ROBOT_PRIOR_AUDIT.json` verify the preserved evidence. `REVIEW_PACKAGE_AUDIT.json` checks all1100 numerical outcomes,13 contrasts and11 warm cost records against those audits, and runs all seven archived reproduction scripts in isolation after removing cached outputs. Auxiliary-predictor MAE is also recalculated; agreement with the original float32 reduction is required within 1e-8 and at all six published decimal places. `BUILD_RECEIPT.json` checks compilation; `VISUAL_REVIEW.json` binds the final inspected PDF. PASS is specific to saved-evidence/numerical/format scope,not independent scientific replication or guaranteed acceptance.

DDIM25 and R3M are complete; they must not resume/relaunch. Read `PROGRESS.md` and `SCIENTIFIC_REVIEW.md` for the exact next publication decision. The remaining concern is scientific contribution sufficiency. The active Goal has not been marked complete. `SUBMISSION_GUIDE.md` describes the prepared artifacts and deferred human fields. No journal submission or public release has occurred.
