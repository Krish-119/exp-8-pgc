import torch

from lab_common import IN_CH, Net, device, train_x

model = Net(IN_CH).to(device)
with torch.autocast("cuda", dtype=torch.float16):
    output = model(train_x[:8])
print("Weight dtype:", next(model.parameters()).dtype)
print("Output dtype:", output.dtype)

