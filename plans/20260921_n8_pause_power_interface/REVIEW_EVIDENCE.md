# Review Evidence

Review date: 2026-09-21, early morning China time. Read-only investigation; no runtime or implementation changes.

## Runtime snapshot

- Coordinator: runs/n8b_replicate_1000u_b10.
- Heartbeat: PAUSED, reason STOP; updated 2026-09-20T15:44:41.161715+00:00.
- State: active_since=null, children=[].
- Complete nodes: 3/8; completed trainings 2/4; completed evaluations 1/4.
- Seed 4301: gate PASS; 6/148 valid successes, 150 records.
- Seed 4302: 130/150 records, no final gate.
- Used active budget: 11375.4/32400 seconds.

## Confirmed analysis-interface mismatch

PF-2 passes loss/n as the second positional argument to discordance_sensitivity, whose second parameter is target_power. The stored targets are 0.02027027027027027 and 0.02702702702702703, although the Markdown report labels the table as target power 0.8.

Independent mathematical fixture: when n=148 and reverse discordance is zero, exact McNemar rejection at alpha=0.05 requires six or more gains. The binomial-tail power at gain probability 0.015 is approximately 0.0248543633990. At 0.053 it is approximately 0.8015338440711.

## Source SHA256

| Relative path | SHA256 |
|---|---|
| scripts/pf2_paired.py | 00e74e33262b009e6f76271302e22f158807a9c309199c7a52959d4a4e587f5b |
| scripts/pf_evidence.py | 7e159ec36916a286d1a8086350ae91ca33944e9e6cc65ebdfd46403f8ea1a32e |
| reports/post_n8_final/pf2/paired_validity_audit.json | 87a03b20d2af9d6d5ce1992b667268422a72af198a0d7a999822f9ab98acddaf |
| reports/post_n8_final/pf2/paired_budget_contrasts.csv | 86ec45b28d460511bba0d790985694276605fc75c7170d54ef159a07bdb41556 |
| runs/n8b_replicate_1000u_b10/heartbeat.json | b166eb2d70053b3f95a7871c10082ba5ee02c4e091bbae3bf5579ff534c69d09 |
| runs/n8b_replicate_1000u_b10/state.json | 16ac285a61a2d6ef80c83cc00170a7a2477f8e30488bafe4c3c0bc55eb400430 |

This review did not independently verify OS process creation times, model binaries, every trajectory, or the uncompleted replication outcomes.
