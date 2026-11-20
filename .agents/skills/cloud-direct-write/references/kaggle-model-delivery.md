# Kaggle model training and delivery

Use this reference for checkpoints, export, deployment tests, and release packages. For submission, credentials, and archive recovery, use [Kaggle operations](kaggle-operations.md).

## Freeze and qualify the workload

- Record code and environment, exact private input versions/hashes, seeds, split groups, run budget, expected saved outputs, and independent test scope. Audit data and group splits before training. Keep translation to a target camera or runtime tied to the intended deployment conditions.
- Smoke-test the components that can fail independently, such as actual GPU tensor operation, render device and backend, native wheels, and a minimal forward/export/target-runtime pass. Use one bounded production-like sample before committing a large render or training budget. Where a dependency path fails, qualify the substitute on the same output contract and keep the old attempt's evidence.
- Fit the model, select the checkpoint, and calibrate quantization with data appropriate to each role. Keep independent test scenes and captures reserved across reruns. Runtime parity probes can use bounded development samples; report them separately from held-out metrics.

## Train and resume by experiment identity

- Save validation-selected best weights for inference. Save last/resume state at verified boundaries with epoch and optimizer steps, optimizer, scheduler, random and sampler state, and scaler when used. Record checkpoint digests and completed work. A weight-only file supports export or a separately identified fine-tune.
- Resume only when the original session reached a supported boundary and the full checkpoint and experiment identity match. Bind recovery to the exact checkpoint, source, inputs, and remaining budget. Preserve the original trace, selected checkpoint and charged work. Check the saved version and artifact availability if a running notebook returns missing outputs.
- Independent CPU work can prepare export, audit, and packaging while GPU work runs. Give each task its own outputs and one writer. Start conversion when the selected weights and identity are verified. For long stages monitor provider records or progress artifacts and use adaptive checks.

## Compile and evaluate the intended delivery

1. Verify PyTorch and ONNX on paired inputs. For an accelerator build, pin the compiler and target runtime, record tensor shape, layout, channel order, dtype, padding, and normalization, and match preprocessed inputs. For K230, validate that normalization is applied once across host preprocessing and the KModel compiler.
2. Compare floating and quantized models on the same held-out data. Report denominators, false positives and misses, and required task outputs. For top-face detection, key slices can include height, angle, visibility, color and motion recovery. A successful compile establishes loadability in the tested runtime. Task metrics and real-device acceptance each need their own evidence.
3. Measure a small representative batch to estimate Simulator throughput. Start independent work early once artifacts are frozen. Where supported, shard by independent scene or whole sequence with deterministic coverage and aggregation. Reuse an existing evaluation only when final model and reference model digests, dataset, evaluation procedure, runtime, and complete coverage agree. Report simulator time as host timing and measure native frame-to-output FPS on the device.
4. Deliver a trial build when requested and label its tested scope. For a final bundle, verify model/checkpoint lineage, include the input/output contract, run instructions, entrypoints, compact reports and archive pointers, and hash each member plus the archive as a whole. Read the archive back and verify the member inventory. Label any pending physical tests and give their entrypoint.

## Observed K230 TopFaceNet V1.1 case

The formal run trained for 100 epochs. Validation selected epoch 92. Its KModel and ONNX matched the trial artifacts byte for byte, so the matching motion Simulator run was reused after the coverage checks. On 934 held-out static scenes, strict mAP@0.5:0.95 changed from 96.57% in ONNX to 93.20% in Simulator. On 1,872 motion frames, all 96 recovery sequences recovered on first visibility and there were 26 false detections while the target was hidden. One historical image was evaluated in both backends. Native K230 timing, calibration, and fresh real-scene accuracy awaited board testing.

These are project-specific observations. The evidence is under the K230 project's "docs/topface/v11": "training/FORMAL_SESSION_PROTOCOL.md", "cloud/compiler-linux-a02/DIAGNOSIS.json", "cloud/conversion-formal-a01/REPORTS_RECEIPT.json", "reports/formal-host-a01/HOST_EVALUATION_RECEIPT.json", and "reports/FORMAL_COMPLETE_RELEASE_A01.json".
