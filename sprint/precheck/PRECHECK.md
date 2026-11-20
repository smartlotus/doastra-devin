# Pre-check on historical checkpoints (generated; do not edit)

3820 legacy rollouts (scan, confirmation, local confirmation), first-hit criterion.
Classes: follow = displaced goal only, both = tolerance overlap, stale = home goal only.
The success tolerance is 15 mm, so the two tolerance discs overlap below a 30 mm shift.

| Policy | Shift | mm | n | Success | follow | both | stale | other |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| act_a0 | home | 0 | 100 | 79% | 79% | 0% | 0% | 21% |
| act_a0 | joint | 20 | 100 | 13% | 6% | 7% | 42% | 45% |
| act_a0 | target | 20 | 100 | 22% | 9% | 13% | 42% | 36% |
| act_a2 | home | 0 | 220 | 80% | 80% | 0% | 0% | 20% |
| act_a2 | joint | 10 | 280 | 80% | 24% | 56% | 1% | 19% |
| act_a2 | joint | 20 | 180 | 44% | 18% | 26% | 29% | 27% |
| act_a2 | joint | 40 | 80 | 12% | 12% | 0% | 16% | 71% |
| act_a2 | object | 10 | 180 | 82% | 82% | 0% | 0% | 18% |
| act_a2 | object | 20 | 180 | 77% | 77% | 0% | 0% | 23% |
| act_a2 | object | 40 | 79 | 67% | 67% | 0% | 0% | 33% |
| act_a2 | target | 10 | 280 | 80% | 22% | 58% | 3% | 17% |
| act_a2 | target | 20 | 180 | 41% | 15% | 26% | 29% | 31% |
| act_a2 | target | 40 | 79 | 11% | 11% | 0% | 19% | 70% |
| act_a2 | target | 52 | 20 | 0% | 0% | 0% | 10% | 90% |
| diffusion | home | 0 | 220 | 82% | 82% | 0% | 0% | 18% |
| diffusion | joint | 10 | 280 | 78% | 19% | 59% | 0% | 21% |
| diffusion | joint | 20 | 180 | 65% | 17% | 48% | 4% | 31% |
| diffusion | joint | 40 | 80 | 12% | 12% | 0% | 18% | 70% |
| diffusion | object | 10 | 180 | 75% | 75% | 0% | 0% | 25% |
| diffusion | object | 20 | 180 | 72% | 72% | 0% | 0% | 28% |
| diffusion | object | 40 | 79 | 68% | 68% | 0% | 0% | 32% |
| diffusion | target | 10 | 280 | 80% | 19% | 61% | 0% | 20% |
| diffusion | target | 20 | 180 | 72% | 16% | 56% | 3% | 25% |
| diffusion | target | 40 | 79 | 11% | 11% | 0% | 32% | 57% |
| diffusion | target | 52 | 20 | 0% | 0% | 0% | 40% | 60% |

Tracking gain, goal-only shift. Successful rollouts stop at their first hit, which biases
the 20 mm values upward; the 40 mm values have no tolerance overlap.

| Policy | Shift | mm | n | Tracking gain | 95% bootstrap |
|---|---|---:|---:|---:|---|
| act_a0 | target | 20 | 100 | +0.12 | [-0.10, +0.32] |
| act_a2 | target | 20 | 180 | +0.24 | [+0.11, +0.39] |
| act_a2 | target | 40 | 79 | -0.05 | [-0.21, +0.11] |
| diffusion | target | 20 | 180 | +0.53 | [+0.26, +0.80] |
| diffusion | target | 40 | 79 | +0.19 | [+0.03, +0.37] |
