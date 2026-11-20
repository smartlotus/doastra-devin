# Task register and stage mapping

All entries are PROPOSED and UNASSIGNED. IDs are task IDs, not actual agent sessions.

| ID | Role | Depends on | Human mapping | Controls cap | Active seconds cap |
|---|---|---|---|---:|---:|
| C00 | R0 | - | - | 0 | UNBOUND |
| A00 | E | C00 | human A0 | 0 | UNBOUND |
| A01 | N | C00 | human A0 | 0 | UNBOUND |
| A02 | A | A00, A01 | human A1 | 512 | 3600 |
| A03 | A | A02 | human A2 | 288000 | 14400 |
| A04 | A | A03 | human A3 | 80000 | 14400 |
| A_BASELINE_Q | A | A01, A02 | separate baseline qualification | UNBOUND | UNBOUND |
| A05 | A | A04, A_BASELINE_Q | human A4 | 800000 | 28800 |
| A06 | S | A05 | human A5 | UNBOUND | UNBOUND |
| A07 | V | A06 | human A6 | UNBOUND | UNBOUND |
| B00 | E | C00 | human B0 | 0 | UNBOUND |
| B01 | B | B00 | human B1 | 512 | 3600 |
| B02 | B | B01 | human B2 | 168000 | 21600 |
| B03 | B | B02 | human B3 | 216000 | 28800 |
| B_BASELINE_Q | B | B00, B01 | separate baseline qualification | UNBOUND | UNBOUND |
| B04 | B | B03, B_BASELINE_Q | human B4 | 672000 | 43200 |
| B05 | S | B04 | human B5 | UNBOUND | UNBOUND |
| B06 | V | B05 | human B6 | UNBOUND | UNBOUND |
| AB_COMBINATION | R0 | A07, B06 | optional new contract | UNBOUND | UNBOUND |

Zero controls means CPU/document work only; missing time caps must be bound before launching a resource-consuming job. Later stages and native baseline training have no implicit budget.
Full acceptance and handoff fields are in GOALS_AND_TASKS.json.
