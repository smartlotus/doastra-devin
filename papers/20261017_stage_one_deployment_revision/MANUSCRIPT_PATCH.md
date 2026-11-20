# Proposed manuscript patch

## Section V-B replacement

Although FTE retains 11.34 million deployed parameters, its current
dynamic-loading implementation exhibits a peak PyTorch CUDA allocation of
1,022.3 MiB during model construction and initial inference. The implementation
initializes the teacher-derived conditioning pipeline before removing the
diffusion denoiser. Thus, the retained parameter count and the measured
initialization peak describe different resource requirements. The measurement
does not isolate checkpoint deserialization, module construction, GPU transfer,
denoiser removal, and first-call workspace allocations, and it does not establish
the minimum peak memory of a standalone FTE deployment. Construction and
cold-call time remain relevant even when steady action generation is fast.

The historical FTE resident snapshot of 80.6 MiB allocated and 130.0 MiB
reserved was measured over 46 windows under a different lifecycle and is not a
standalone cold-start result. A standalone encoder-and-head deployment remains
future work; its memory, loading time and numerical equivalence are not measured
here.

## Table caption and columns

Replace the loading-table caption with:

> Cold-start behavior and peak PyTorch CUDA memory, including construction and first inference. Peak columns report allocated/reserved memory; values are per instance, not combined across seeds.

Use the following replacement rows:

```text
Policy & Load (ms) & First call (ms) & Peak allocated (MiB) & Peak reserved (MiB)
FTE 6101 & 8,745.13 & 1,025.51 & 1,022.3 & 1,042.0
FTE 6102 & 7,225.96 & 842.93 & 1,022.3 & 1,042.0
Frozen 6101 & 365.21 & 761.72 & 103.8 & 128.0
Frozen 6102 & 374.55 & 742.61 & 103.8 & 128.0
FT 6101 & 551.77 & 765.44 & 103.8 & 128.0
FT 6102 & 585.38 & 814.49 & 103.8 & 128.0
DDPM100 & 7,260.21 & 2,783.00 & 1,143.6 & 1,248.0
```

The original manuscript and PDF remain unchanged until a later compile and
visual verification step.
