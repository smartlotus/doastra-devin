# Fixed uniform schedule, dx reconstruction weight arm

This is a new scientific **draft**, not a launched experiment or admitted provider
job. Root owns the decision, source freeze, provider, credentials, shared state and
Git. Old exposure screen remains `STOP_EXACT_SCREEN`.

The proposed arm starts from the original dose120/886101 final10000 complete
model/optimizer/RNG state, consumes the existing uniform4000-window sequence once
at batch4 for1000 updates, and reads the original908 training anchors once at the
final endpoint. No baseline probe, new control training, mixed sampler, native
episode, intermediate selection or rescue update belongs to the one-arm design.

Only the coefficient on valid raw `abs(dx)>0.2` normalized L1 reconstruction
terms changes from1 to4. The threshold is evaluated on original raw labels.
`objective.weighted_forward` calls original `ACTPolicy.forward` exactly once;
a temporary model-output hook adds3 times the selected dx L1 terms divided by
`B*16*4`. The original posterior sample, every unselected reconstruction term,
KL10 and all padded denominator slots are preserved. Weight1 returns the original
loss object unchanged. No output scaling or loss renormalization is applied.

`backend.Backend` inherits the original verified data loader, model construction,
optimizer setup, deep state restoration and `predict_raw`. It overrides only the
loss used by the update and the new checkpoint identity. It rejects any reused
source drift, a different restoration fingerprint, or a runtime different from
the old uniform endpoint's own saved runtime. The old packet root
`research/__init__.py` must be included: the current shared checkout added
`pkgutil.extend_path`. The exact required old file is in the draft manifest.

The old control is reusable **conditionally**, under exactly matched source,
initializer, normalization, dataset, RNG, schedule and runtime. Its saved capsule
runtime is Python3.13.15, Torch2.10.0+cu128, CUDA12.8, Tesla T4 and
Linux6.18.55/glibc2.39. Python3.13.16, another GPU or another source identity fails
the one-arm comparison. No current target VM has been checked. If exact reuse is
unavailable, the minimum scientific correction is a separately frozen fresh
uniform+dx4 pair on the same current runtime, each1000 updates. That changes the
new scope to2000 updates and1816 endpoint predictions and needs Root's decision;
this module does not quietly execute it.

The unchanged gate requires control lateral dx MAE>0.01, candidate lateral dx
MAE<=0.8*control, and all four retained channel MAEs<=control+max(0.01,
0.05*control). The additional boundary requires retained `frame<16` dx MAE on
the same120 anchors<=0.03989435250267153. Every condition must pass. Missing a
condition closes this exact new arm without extra updates or seed search.

Run the CPU audit from the project root:

```powershell
python -B -m research.b1_objective_weight_20261028.verify_numeric
```

It reads only known saved action arrays, metadata/source and numeric receipts,
hashes the original archives and parses primitive runtime metadata from the old
uniform checkpoint `data.pkl`. Hashing reads raw state bytes; it never unpickles
or materializes tensors. It
writes only the assigned report directory, verifies existing output equality on
rerun, and needs NumPy. `CONTRACT_DRAFT.json` and `INPUT_MANIFEST.json` are emitted
by `prepare.py`; no environment package is installed or downloaded.

The model loop API is `arm.run(schedule_path, output, backend, draft, boundary)`.
It is intentionally not a provider launcher. Before any model execution Root
must use the existing supervised owner path, bind this source and the draft,
and supply the original absolute-clock/STOP/closeout boundary. The new scientific
window is at most1200s, inside the unchanged2400s whole-job budget with900s
closeout and original300s operation guards. This leaves at most300s for all other
setup; cold installation/staging and complete persistence/readback have **not**
been shown to fit. The old3900s wrapper/1800s setup is incompatible with a claim
of2400s production admission. No guard was lowered and no old budget was reset.

CPU validation proves the objective arithmetic, exact scheduled label support,
threshold/padding boundaries and retention decisions. Torch hook/autograd,
training, cloud lifecycle and closed-loop learning remain unexecuted.
