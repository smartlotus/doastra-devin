# Final ACT evidence update

The English comparison manuscript now incorporates all 382 executable ACT units from the original 384-unit contract. The final two original UNKNOWN outcomes remain explicit and were not replayed. The previous ACT112 PDF and its build receipt are preserved.

## Findings and interpretation

- ACT records 151 successes and 231 failures. Home success is 76/190; target-X-plus-30-mm success is 75/192. The four checkpoints record 26/94, 30/96, 48/96 and 47/96 successes in dose/seed order 24_7101, 24_7102, 96_7101 and 96_7102.
- Within the shifted condition, dose96 records 49/96 successes and dose24 records 26/96. These are descriptive results conditional on the two registered optimization seeds and shared roots. No ACT confidence intervals, hypothesis tests or confirmatory effect estimates are reported.
- All 375 retained ACT trajectories were reconciled with their accepted episodes. Of 234 episodes that reach the position threshold, 83 fail the simultaneous position-and-yaw criterion. Seven historical trajectories remain unavailable. This identifies a pose-completion limitation without attributing its cause.
- Formal counters total 249,940 controls, 12,497,000 physics steps and 41,799 neural queries. The 188 recorded cumulative qualification queries are separate. Queries are not inferred from the action-chunk interface.
- SmolVLA, pi0 and retained-pool evidence remain in their original protocols. Their results are not pooled with ACT or interpreted as matched-budget architecture effects.

## Changes

The abstract, methods, ACT results, failure analysis, costs, discussion, reproducibility and limitations now use the final evidence. Generated tables and the four-panel figure were regenerated. Figure B and the ACT384-contract table rows omit intervals; the historical retained-pool protocol keeps its existing Wilson summaries, including its older native-ACT instances.

The table generator cross-checks every final CSV unit against the contract and accepted results, all summary groups, original exact counters, trace coverage and UNKNOWN fields. Final artifacts and compact cloud-audit receipts are included in the provenance manifest. Historical snapshot generation remains supported. The build publishes logs and receipts atomically to tolerate existing Windows readers.

## Verification and artifact

The following commands completed successfully on 11 November 2026 Pacific time:

```powershell
python -B papers/20261105_strong_model_comparison/make_tables.py --act-through 62
python -B papers/20261105_strong_model_comparison/make_figure.py
python -B papers/20261105_strong_model_comparison/verify_manuscript.py
python -B papers/20261105_strong_model_comparison/build_manuscript.py --pdf main-act382.pdf
```

The source verifier returned PASS. A separate read-only reviewer independently reconstructed the outcomes, dose groups, trajectory counts and costs from accepted evidence. All ten rendered pages were visually inspected, all fonts are embedded, and compilation reported no overfull boxes, undefined references or missing characters. `BUILD_RECEIPT.json` binds the PDF, derived evidence, source files and rendered pages.

- PDF: `main-act382.pdf`
- SHA-256: `a3b524a41a2416d84879a46f00ddc000e1593598711afdd4935894bb7f124098`
- Pages: 10
- Status: anonymous local English draft, not submitted

This update made zero model, physics, training or provider calls. Complete ACT process archives remain in cloud storage; the manuscript build used compact accepted evidence and retained source files. No additional ACT run is required. Author details, journal formatting and submission remain separate editorial work.
