import torch


print("PyTorch version:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    props = torch.cuda.get_device_properties(0)
    print("GPU name:", props.name)
    print("Compute capability:", ".".join(map(str, torch.cuda.get_device_capability(0))))
    print("GPU memory (GB):", round(props.total_memory / 1024**3, 1))
else:
    print("A CUDA GPU is required for the training steps.")


