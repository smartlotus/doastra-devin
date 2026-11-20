# N18 operator guide

Exact run: `runs/known_endgame_learning_20261011`; one qualified known endgame, twelve source windows, original seeds6101/6102, four200-update matched arms, four600-prefix/400-tail episodes. Zero scientific teacher action queries or new resets. Total50 active minute cap; expected3–6 minutes.

- Launch: `发车N18已知收尾学习.bat`; one registered run, automatically staged features → trainings → known-state evaluation.
- Observe: `监控N18已知收尾学习.bat`; Q closes only observation. No launch/pause/resume key dispatch.
- Pause: `暂停N18已知收尾学习.bat`; optimizer-update and six-scripted-step safe boundaries, not arbitrary instruction-level interruption.
- Resume: `恢复N18已知收尾学习.bat`; same run and source identity, completed stage/episode hashes skipped, model/optimizer/RNG and cumulative stage time retained. At most one unfinished simulated episode replays; exhausted stage caps stop without extension.
- Status: `查看N18已知收尾学习.bat`.

Feature binding is CPU-only and may coexist with other compute. Heavy training/rendering uses existing serial admission and project ownership. The worker is detached; closing observation or a finished launcher does not own its lifetime. Human STOP remains effective. No periodic App heartbeat is created; the active goal waits near estimated completion.

The N15 full two-case collection gate remains failed. N18 uses only an independently verified successful07 subset with its own limited question. A complete local learning signal requires both candidates to recover while both matched controls fail; it is a known-source-state ability observation, not fresh-state generalization, confirmation or novelty.
