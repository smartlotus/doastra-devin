# One changed action block rescued all three selected near-goal failures

Kaggle 145369822 v1 completed all six continuations from the three previously qualified physical states. The original head reproduced every action, observation digest, integration digest, query and terminal outcome from each archived failure. From the same state, substituting the other recovery head's six actions once and returning control to the original head produced three successes. The first-block proposals differed by a mean of 1.707, 2.617 and 3.568 mm per lane. [Raw trace audit](AUDIT_001.json)

| Root | Cut | Original result | Success with substituted block | Position and yaw errors at success |
|---|---:|---|---:|---:|
| mr-r06 | 126 | Timeout at 1,000 | 412 | 14.46 mm, 2.93° |
| mr-r07 | 132 | Timeout at 1,000 | 258 | 13.91 mm, 2.78° |
| mr-r08 | 156 | Timeout at 1,000 | 294 | 13.23 mm, 2.62° |

The original head issued a different first query after handback in each substituted branch. The substitution increased position error at handback in all three cases. First residence inside 15 mm shortened from 78 to 76 samples on r06 and from three to two samples on r07 and r08. Each substituted branch later reentered the position band at the success step. The remaining 280, 120 and 132 controls after handback were executed by the original head. These observations support sensitivity to the initial action block and subsequent closed-loop recovery. Immediate position retention does not explain these rescues. The intervention simultaneously changes physical state, pixel and joint history and the original head's subsequent predictions. This design cannot isolate those pathways or the role of contact geometry. [Band chronology](BAND_READOUT_001.json)

The registered result is `LOCAL_SIBLING_BLOCK_EFFECT` for three opened cases chosen after their original outcomes were known. Each other head was successful from the same root on its own original trajectory. The choice of intervention time and these root outcomes therefore cannot estimate prospective rescue or harm rates. The action change might work because of its direction, or small perturbations in other directions might also move these trajectories to recoverable states. The earlier matched-supervision recipe remains closed at the two-seed gate. [Matched baseline](../matched_recovery_fit_cpu/NATIVE_REPORT_001.md)

The saved experiment consumed 835.485 active seconds, 3,136 controls, 156,800 substeps, six restores and 539 FTE calls, including 12 historical parity calls. It used zero teacher action queries, optimizer updates and resets. The 21-member archive has 2,949,120 bytes and SHA-256 `246e6ea9a33602b50efd0d16670b7eae0c9d3eecc9edac902eaa33ecc4cd60f6`. Private Drive object `1SArC24E6fup3P3Fkjc7H7fdOLEhnmqKK` passed full-byte readback and independent metadata verification through workflow 43845170654. [Acceptance](cloud001/ARCHIVE_ACCEPTANCE.json)
