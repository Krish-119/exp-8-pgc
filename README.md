# Mixed Precision Model Training (PGC Experiment 8)

This repository implements the CUDA mixed precision lab in `Experiment8_Mixed_Precision_Lab_Manual.pdf`. The manual itself labels the lab **Experiment 7**; this repository follows the requested Experiment 8 name. It compares FP32 and automatic mixed precision (AMP) training of the same convolutional network, then sweeps batch sizes.

## Requirements

- NVIDIA GPU with CUDA and a working driver (4 GB or more GPU memory recommended)
- Python 3.9 or newer
- CUDA-enabled PyTorch, torchvision, matplotlib
- Internet for the first CIFAR-10 dataset download, or a locally supplied `data/` folder

Install the CUDA-enabled PyTorch and torchvision build for your machine using the instructions at [PyTorch Get Started](https://pytorch.org/get-started/locally/), then install matplotlib with `python -m pip install matplotlib`. A generic `pip install -r requirements.txt` may select a CPU build on some systems, so check CUDA before training.

## Run

Run all commands from this repository directory:

```powershell
nvidia-smi
python step0_check.py
python step2_fp32.py
python step3_see_autocast.py
python step3_amp.py
python step4_batch_sweep.py
python step4_batch_sweep.py 512 1024 2048
python step5_compare.py
```

The larger batch sweep is optional. Stop increasing batch size once both modes run out of memory. In another terminal, use `nvidia-smi -l 1` during training and capture screenshots for the lab submission. To shorten all runs consistently, set `EPOCHS = 3` in `lab_common.py`. To use MNIST, set `DATASET = "MNIST"` there; do not mix datasets when comparing runs.

Each run appends to `results.csv`; the comparison script uses the latest result for each mode and batch size. It prints the comparison and writes `comparison.png`. Copy actual measurements into `RESULTS_TEMPLATE.md`. Generated data, results, and charts are ignored by Git until you choose to include them in a submission. No GPU measurements are included in this initial repository because they have not been run.

