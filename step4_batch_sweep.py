import argparse
import gc

import torch

from lab_common import EPOCHS, run_experiment, save_result

parser = argparse.ArgumentParser(description="Compare FP32 and AMP across batch sizes")
parser.add_argument("batch_sizes", nargs="*", type=int, default=[32, 64, 128, 256])
args = parser.parse_args()
if any(size <= 0 for size in args.batch_sizes):
    parser.error("Batch sizes must be positive")

for use_amp in (False, True):
    for size in args.batch_sizes:
        label = "AMP" if use_amp else "FP32"
        try:
            result = run_experiment(use_amp, size)
        except torch.cuda.OutOfMemoryError:
            gc.collect()
            torch.cuda.empty_cache()
            print(f"[{label}] batch={size} OUT OF MEMORY")
            result = dict(mode=label, batch_size=size, epochs=EPOCHS,
                          avg_epoch_s="OOM", total_s="OOM", final_acc="OOM", peak_mem_mb="OOM")
        save_result(result)

