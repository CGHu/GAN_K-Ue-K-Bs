# import torch
# import numpy as np
# row_data = torch.from_numpy(np.load("../data/demo_K8_count100.npy"))
# print(row_data[0])

import torch

print("PyTorch 版本:", torch.__version__)
print("MPS 是否可用（Apple Silicon 加速）:", torch.backends.mps.is_available())
print("CPU 始终可用:", True)