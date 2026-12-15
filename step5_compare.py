import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

results_file = Path("results.csv")
if not results_file.exists():
    raise SystemExit("No results.csv yet. Run the training scripts first.")

rows = {}
with results_file.open(newline="") as source:
    for row in csv.DictReader(source):
        rows[(row["mode"], int(row["batch_size"]))] = row  # latest run wins
batch_sizes = sorted({size for _, size in rows})


def value(mode, size, key):
    row = rows.get((mode, size))
    try:
        return float(row[key]) if row else None
    except (TypeError, ValueError):
        return None


print(f"{'Batch':>6} | {'Mode':>5} | {'Epoch time (s)':>14} | "
      f"{'Peak mem (MB)':>13} | {'Test acc (%)':>12}")
print("-" * 64)
for size in batch_sizes:
    for mode in ("FP32", "AMP"):
        row = rows.get((mode, size))
        if row:
            print(f"{size:>6} | {mode:>5} | {row['avg_epoch_s']:>14} | "
                  f"{row['peak_mem_mb']:>13} | {row['final_acc']:>12}")

print("\nAMP compared with FP32:")
for size in batch_sizes:
    fp_time, amp_time = value("FP32", size, "avg_epoch_s"), value("AMP", size, "avg_epoch_s")
    fp_mem, amp_mem = value("FP32", size, "peak_mem_mb"), value("AMP", size, "peak_mem_mb")
    fp_acc, amp_acc = value("FP32", size, "final_acc"), value("AMP", size, "final_acc")
    if all(v is not None for v in (fp_time, amp_time, fp_mem, amp_mem, fp_acc, amp_acc)) and amp_time and fp_mem:
        print(f"  batch {size:>4}: speed-up {fp_time / amp_time:.2f}x, "
              f"memory saved {100 * (1 - amp_mem / fp_mem):.0f}%, "
              f"accuracy difference {amp_acc - fp_acc:+.2f} points")

print()
for mode in ("FP32", "AMP"):
    successful = [size for size in batch_sizes if value(mode, size, "avg_epoch_s") is not None]
    print(f"Largest *tested* batch size that fits ({mode}):", max(successful) if successful else "none")

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
width = 0.38
for axis, key, title in ((axes[0], "avg_epoch_s", "Time per epoch (s)"),
                         (axes[1], "peak_mem_mb", "Peak GPU memory (MB)")):
    for offset, mode in enumerate(("FP32", "AMP")):
        heights = [value(mode, size, key) or 0 for size in batch_sizes]
        axis.bar([i + offset * width for i in range(len(batch_sizes))], heights, width, label=mode)
    axis.set_xticks([i + width / 2 for i in range(len(batch_sizes))], batch_sizes)
    axis.set_xlabel("Batch size")
    axis.set_title(title)
    axis.legend()
fig.tight_layout()
fig.savefig("comparison.png", dpi=150)
print("\nSaved comparison.png")

