# ACT cloud-first storage

The cloud route packages ACT process data on Kaggle and uploads it directly to the folder in `DRIVE_EXPORT_CONTRACT.json`. The queue's cloud collector reads five bounded JSON members from the exact saved version and independently checks the Drive object's ID, byte length and SHA-256. It keeps cloud archive references for closeout and publishes the usual lightweight results.

## API queue

`auto_api.py` runs the remaining finite ACT queue from the current acceptance ledger. It uses the pinned CPU preflight and GPU compute entrypoints. `pack_compute_cloud.py` mounts the exact private Kaggle compute version, verifies the native records and builds the complete archive on Kaggle. A private GitHub-hosted job fetches that single cloud archive, checks its size and SHA-256, writes it to the reserved Drive file ID and reads every stored byte back. `transfer_compute_cloud.py` verifies the job receipt and Drive metadata, accepts the completed prefix and writes the compact science result. The controller then prepares the next revision.

The Windows host keeps manifests, compact results and an attempt journal. The transfer receives a single-file upload link, a signed Kaggle output link and a short-lived Drive access token through a temporary encrypted GitHub Actions secret. The controller removes the secret when the job reaches terminal status. The workflow uses the pinned private code commit and runs at most once per transfer ref. Reconcile that run and reserved Drive file ID after an uncertain send.

The controller uses the existing `.runtime/act_auto_queue` launch and event records. The existing status and pause controls read the same records and STOP marker. On recovery, verify the previous process identity and reuse the existing Kaggle and GitHub receipts before restarting `auto_api.py` with the verified workflow source commit. The local coordinator must remain running for new admissions. Kaggle and GitHub finish their admitted jobs independently.

Within its seven-day wall-time bound, the controller waits through temporary network failures and rechecks the configured proxy, HZVPN ports and system route. It resumes from durable receipts. An interrupted transfer submission is sent again only after the original Git branch and workflow run are confirmed absent and the reserved Drive file is confirmed absent. Recovery keeps the original commit, archive digest and Drive file ID while refreshing temporary credentials. A known GitHub run is observed through its exact identity.

`finish_api.py` follows the same acceptance ledger under its own single-owner lock. After the final acceptance it waits for the queue lock, rehashes the original evidence, and publishes `../final_results/ACT_RESULTS.csv`, `ACT_SUMMARY.json` and `ACT_RESULT_REPORT.md`. Its seven-day bound and process identity are recorded with its launch. It performs no compute submissions or archive uploads. Temporary Drive metadata transport failures are retried; evidence mismatches stop publication.

ACT043–ACT054 originals were independently rehashed on private CPU kernel `144455088 v1`. All 1,886 files totaling 2,681,614,826 bytes passed, together with native results, trajectory metrics and terminal archive members. The stable `evidence043_054` directory retains only the 70,512-byte receipt and its source binding. `audit_cloud.py verified` reconstructs the exact audit inputs and notebook from the tracked frozen sources and acceptances, allowing the final audit to verify these records without hydrating old archives on Windows. The audit made zero scientific calls and zero Drive writes.

## Editor route history

Version 2 of the private [Drive probe](https://www.kaggle.com/code/lotus30/act-direct-google-drive-probe-20261108) ran on CPU. Its receipt reports `failed_stage=kaggle_secret` and `error_type=ConnectionError`. The probe did not reach the Google API. The exact Save receipt and probe output are in `.runtime/act_cloud_first/drive_probe_143349388_v2/`.

Open the dedicated probe in the Kaggle editor. Under **Add-ons → Secrets**, attach the existing `DOASTRA_GDRIVE_OAUTH_JSON` to this notebook, keep Internet enabled, and run the script from the editor. It prints a receipt with the status and failure stage. The expected success status is `DRIVE_EXPORT_FULL_BYTE_SHA_COMMITTED`. Credentials stay in Kaggle Secrets.

If the editor reports `ConcurrencyViolation`, copy any unsaved edits before refreshing the page, then recheck the Secret and click **Run All**. The immediate editor probe does not require creating another saved version. [Kaggle staff guidance](https://www.kaggle.com/discussions/product-feedback/412643)

A local synthetic transfer of 8,454,144 bytes passed multiple-chunk upload and full SHA-256 readback. The receipt is in `.runtime/act_cloud_first/local_drive_multichunk_check/RECEIPT.json`. Regression tests cover partial acknowledgement and a transient server error on the same upload session.

The editor probe wrote two 37-byte files to the target Drive folder on 2026-11-08 at 13:58 +08. Independent Drive downloads matched the expected contents and SHA-256 `fcd75f3a002febf86902f7e05f4f0018058fc1975257ccef5f5caaaa09e2d629`. Kaggle still reported saved version 2. Use **Save Version → Save & Run All** from the attached editor to test a background version, then verify its output receipt and the corresponding Drive object.

The next ACT notebook package checks the exact writable Drive folder before the evaluation, archives the whole Kaggle working tree including any history relay, and produces `ACT_NATIVE_EVIDENCE.json` and `ACT_TRACE_SUMMARY.json` from the original episode records. The archive matched all 188 original ACT053 members in a local fixture, including its history relay.

The private [ACT054 CPU verifier](https://www.kaggle.com/code/lotus30/doastra-act054-cloud-native-evidence-20261108) ran on Kaggle as kernel 143365773 version 1. It mounted the original ACT054 version 1 output, rehashed all 187 files, and validated the native records and trace metrics for all 16 episodes. The 893-byte receipt at `.runtime/act_cloud_first/native_evidence_probe_054/ACT054_CLOUD_NATIVE_EVIDENCE_PROBE.json` matched the historical acceptance and science rows. Its SHA-256 is `62b9ccee2578ff3dbba07498f78ca7a707aa2b3326de6894f351c5cb04da542f`. This run performed zero scientific calls and zero Drive writes. An offline ACT054 fixture exercised the lightweight collector and rejected a wrong Drive object ID. Formal resumption still requires verified background Drive authorization and cloud preparation for successor inputs.

## Editor recovery steps

ACT055 demonstrated the full production transfer. Kaggle publisher `143349388 v9` mounted all 187 files from the original compute version, wrote a 27,153,064-byte Drive archive, and read back every byte to verify SHA-256. Local acceptance uses compact evidence and an independent Drive metadata check. [ACT055 acceptance](../continuation028/ACCEPTANCE055.json)

For ACT056 onward, run the following stages with the project Kaggle SDK environment. Here `N` is the next revision and `V` is the previous accepted publisher version.

1. Prepare the revision with `finite_chain/prepare.py make N --deferred-drive`. Use `finite_chain/preflight_cloud.py stage_production N`, `submit N --production`, then `observe N --production`. The compute submission requires the exact source-bound CPU verification receipt.
2. Submit once with `finite_chain/provider.py save N`. Track its exact returned Kaggle version to terminal status. If the Save response is missing, reconcile the original transaction and Kaggle ref before any new Save.
3. Run `cloud_first/build_compute_cloud_input.py N`. This binds the exact provider inventory, frozen scope and completed prefix using three bounded JSON downloads. The script prints the path to its publisher input.
4. Run `cloud_first/publish_legacy055.py stage INPUT --base-version V`. This saves the private publisher draft at `V + 1`. In the [existing Kaggle publisher editor](https://www.kaggle.com/code/lotus30/act055-cloud-editor-retry-20261108/edit), refresh to that draft and use **Save Version → Save & Run All** once. That starts `V + 2` with the attached Secret. ACT055 v8 showed that an API-started run can lose Secret access even when the mount is correct.
5. Run `cloud_first/publish_legacy055.py accept INPUT --base-version V --version P`, where `P` is the completed editor version. This verifies source, exact inventory, native commits, full cloud byte readback and Drive metadata before updating the acceptance chain and science summary. Reconcile the same version and Drive object if publication is interrupted.

After the compute Save, `cloud_first/build_compute_cloud_input.py N --wait-seconds 14400 --stage-from-version V` follows the exact compute version for up to four hours and stages the verified publisher draft once. When the watcher reports `ACT_PUBLISHER_EDITOR_DRAFT_READY`, continue at the editor action in step 4.

Read the [current handoff](../../../../.ops/PROJECT.md) for the active revision and exact Kaggle IDs. Respect STOP and the existing run owner. The combined queue refuses a revision frozen for separate publication.

For another AI working in this checkout, pass this request:

> Read AGENTS.md, .ops/PROJECT.md and this cloud-first guide. Continue the remaining ACT queue at the next unexecuted unit from the original acceptance chain. Use Kaggle for compute and cloud-side evidence validation, write complete process data directly to the existing Drive project folder, and download only compact results and verifiable receipts. Preserve the original unit order, scientific budgets and the two UNKNOWNs. Use the existing queue controls and verify the exact provider identities before changing run state. Confirm Drive archive integrity before any local reclamation.
