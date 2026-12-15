# Results and discussion

Fill these tables using your own GPU runs. Do not substitute example values.

## Table 1: System details

| Item | Your value |
| --- | --- |
| GPU name | |
| GPU memory (GB) | |
| Compute capability | |
| Tensor Cores available? | |
| PyTorch version | |
| Dataset used | |

## Table 2: FP32 vs AMP at batch size 128

| Metric | FP32 | AMP | Change (AMP vs FP32) |
| --- | --- | --- | --- |
| Average time per epoch (s) | | | |
| Total training time (s) | | | |
| Final test accuracy (%) | | | |
| Peak GPU memory (MB) | | | |
| Speed-up (FP32 time / AMP time) | | | |

## Table 3: Batch size sweep

| Batch size | FP32 time (s) | FP32 memory (MB) | FP32 accuracy (%) | AMP time (s) | AMP memory (MB) | AMP accuracy (%) |
| --- | --- | --- | --- | --- | --- | --- |
| 32 | | | | | | |
| 64 | | | | | | |
| 128 | | | | | | |
| 256 | | | | | | |

## Table 4: Largest batch size tested that fits

| Mode | Batch size | Peak memory (MB) |
| --- | --- | --- |
| FP32 | | |
| AMP | | |

## Discussion

1. Which helped more on your GPU: AMP or increasing batch size? Give measurements.
2. Why was accuracy similar even though some operations used FP16?
3. What does GradScaler do, and what could happen without it?
4. Why can batch size 32 underuse a GPU?
5. How would these results change hourly cloud GPU cost? Calculate an example.

## Conclusion

Summarize the measured time, memory, and accuracy differences in 3-4 lines.

## Evidence

Add `comparison.png`, `results.csv`, and screenshots of `nvidia-smi` during FP32 and AMP runs to your submission.

