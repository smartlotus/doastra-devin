# Frozen R3M publication control

Exact run: `runs/paper_robot_prior_20261012`. The six stages are train6101,eval6101,cost6101,train6102,eval6102,cost6102. Each head stops at3000 committed updates regardless of validation or test scores. Both evaluate all100 retained P1 states. No teacher sampler or other task runs. Preparation is not efficacy evidence.

Root BAT entries: `发车论文R3M表征对照.bat`, `暂停论文R3M表征对照.bat`, `恢复论文R3M表征对照.bat`, `监控论文R3M表征对照.bat`, `查看论文R3M表征对照状态.bat`. They use `scripts/run.ps1 fte-module research.p1_closeout.pipeline robot-prior ACTION`. The monitor is read-only; Q closes it without stopping a worker. Its current-run heartbeat shows genuine stage/update/episode progress. Closing the launch window after dispatch does not control the worker.

New launch refuses an existing identity. Resume binds the unfinished exact run and verifies frozen source/input/checkpoint hashes. Completed stages are skipped by stored receipt SHA. Human/global STOP remains authoritative; training saves full model,AdamW,Python/NumPy/Torch/CUDA RNG and sampler state at update boundaries. Serving finishes and commits the current episode before pausing. Abrupt exits can replay an uncommitted unit and retain attempted-call overhead. The elapsed limit is nominal, never a policy-failure threshold.

The official R3M checkpoint,derived visual weights,features and large training states are local project-cache artifacts. Private Git backup contains code,identities and qualification evidence,not a public model/data release. The encoder is frozen with BN statistics held in evaluation mode. Feature caching is accounted separately from new head learning and does not make inherited pretraining free.

Native evidence checks genuine4-to8 training resume against continuous8,all optimizer/RNG/model states,identical real short serving,raw action lanes,initial-state fingerprints and111-counted-call timing. It does not establish that the R3M policy learns the task or that the paper is publication-ready.
