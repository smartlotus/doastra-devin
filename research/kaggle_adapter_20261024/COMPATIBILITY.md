# Reuse of the Colab experiment implementation

Keep the Colab implementation and closed runs unchanged. The scientific model,
input hashes, splits, seeds, episode IDs, metrics and budgets remain reusable.

The infrastructure boundary requires a separate Kaggle adapter:

| Component | Existing Colab behavior | Kaggle requirement |
| --- | --- | --- |
| Allocation | Colab UUID, proxy, kernel WebSocket | Private Kaggle kernel/version and session |
| Working directory | `/content/` with exact VM identity | `/kaggle/working/` with provider run identity |
| Inputs | Drive credentials and renewal exchange | Private immutable inputs or a separately authorized transport |
| Environment | Python 3.13.16 exact build; frozen wheel archives | Same dependency versions plus explicit new runtime qualification |
| Torch | 2.10.0+cu128; torchvision 0.25.0+cu128 | Restore these versions, not the default CPU packages |
| Result persistence | Drive full-byte/hash readback and VM release | Saved version output, download/hash validation, session termination |
| Resume | Original scope and committed units | Same completed/UNKNOWN exclusions; new execution identity |

`research/act_time_formal_archive_20261024/bootstrap.py` checks `/content/`,
Colab UUID and boot identity and performs Drive access exchanges.
`research/pusht_formal_eval_20261024/restore_environment.py` checks the exact
original Python build. Neither should be edited or given fabricated metadata to
make Kaggle pass. The original wheel hashes and compatible native lock derivation
are reusable, but the new platform needs actual environment and native acceptance.

The first two Kaggle tests requested T4. The second confirms no `nvidia-smi`
and no `/dev/nvidia*` devices in that execution, alongside CPU-only Torch.
Installing CUDA wheels cannot supply missing accelerator hardware. Resolve actual
GPU allocation before restoring the 4.5 GB environment and model/data assets.
The third test uses an explicit SAVE_AND_RUN_ALL notebook to distinguish submission
mode from script behavior; its result must be read before deciding the next step.
