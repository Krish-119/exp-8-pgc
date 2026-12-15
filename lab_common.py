"""Shared data, model, training, and result code for the mixed precision lab."""

import csv
import time
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torchvision import datasets

DATASET = "CIFAR10"  # Change to "MNIST" for a lighter run.
EPOCHS = 5
RESULTS_FILE = Path("results.csv")
FIELDS = ["mode", "batch_size", "epochs", "avg_epoch_s", "total_s", "final_acc", "peak_mem_mb"]

if not torch.cuda.is_available():
    raise RuntimeError("CUDA GPU unavailable. Run step0_check.py and install CUDA-enabled PyTorch.")

device = torch.device("cuda")
torch.backends.cudnn.benchmark = True


def load_data():
    dataset_class = getattr(datasets, DATASET)
    train_ds = dataset_class("./data", train=True, download=True)
    test_ds = dataset_class("./data", train=False, download=True)

    def to_tensor(ds):
        x = torch.as_tensor(ds.data)
        if x.ndim == 3:
            x = x.unsqueeze(-1)
        x = x.permute(0, 3, 1, 2).float() / 255.0
        y = torch.as_tensor(ds.targets, dtype=torch.long)
        return x, y

    train_x, train_y = to_tensor(train_ds)
    test_x, test_y = to_tensor(test_ds)
    mean = train_x.mean((0, 2, 3), keepdim=True)
    std = train_x.std((0, 2, 3), keepdim=True)
    train_x = (train_x - mean) / std
    test_x = (test_x - mean) / std
    return train_x.to(device), train_y.to(device), test_x.to(device), test_y.to(device)


train_x, train_y, test_x, test_y = load_data()
IN_CH = train_x.shape[1]


def block(c_in, c_out, pool=False):
    layers = [nn.Conv2d(c_in, c_out, 3, padding=1), nn.BatchNorm2d(c_out), nn.ReLU()]
    if pool:
        layers.append(nn.MaxPool2d(2))
    return layers


class Net(nn.Module):
    def __init__(self, in_ch=3, num_classes=10):
        super().__init__()
        self.features = nn.Sequential(
            *block(in_ch, 64),
            *block(64, 128, True),
            *block(128, 256, True),
            *block(256, 256),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
        )
        self.classifier = nn.Linear(256, num_classes)

    def forward(self, x):
        return self.classifier(self.features(x))


@torch.no_grad()
def evaluate(model, use_amp):
    model.eval()
    correct = 0
    for i in range(0, len(test_x), 1000):
        with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            predictions = model(test_x[i : i + 1000]).argmax(1)
        correct += (predictions == test_y[i : i + 1000]).sum().item()
    return 100 * correct / len(test_x)


def run_experiment(use_amp, batch_size, epochs=EPOCHS, lr=1e-3):
    label = "AMP" if use_amp else "FP32"
    torch.manual_seed(0)
    torch.cuda.empty_cache()
    baseline_memory = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    model = Net(IN_CH).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    times = []
    accuracy = 0.0
    try:
        for epoch in range(1, epochs + 1):
            model.train()
            torch.cuda.synchronize()
            start = time.perf_counter()
            order = torch.randperm(len(train_x), device=device)
            for i in range(0, len(order), batch_size):
                indices = order[i : i + batch_size]
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                    loss = F.cross_entropy(model(train_x[indices]), train_y[indices])
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            torch.cuda.synchronize()
            times.append(time.perf_counter() - start)
            accuracy = evaluate(model, use_amp)
            print(f"[{label}] batch={batch_size} epoch {epoch}/{epochs} "
                  f"time={times[-1]:.2f}s loss={loss.item():.3f} test acc={accuracy:.2f}%")
        peak_mb = (torch.cuda.max_memory_allocated() - baseline_memory) / 1024**2
        average = sum(times[1:]) / (len(times) - 1) if len(times) > 1 else times[0]
        return dict(mode=label, batch_size=batch_size, epochs=epochs,
                    avg_epoch_s=round(average, 2), total_s=round(sum(times), 2),
                    final_acc=round(accuracy, 2), peak_mem_mb=round(peak_mb))
    finally:
        del model, optimizer, scaler
        torch.cuda.empty_cache()


def save_result(result):
    new_file = not RESULTS_FILE.exists()
    with RESULTS_FILE.open("a", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=FIELDS)
        if new_file:
            writer.writeheader()
        writer.writerow(result)

