import os
import random

import numpy as np
import torch
from torch_geometric.loader import DataLoader

from Loss_func import *
from HeteroData_no_up_edge import *
from data.load_data import RISGraphDataset
from test import test_model
from val import validate


def train_one_epoch(model, loss_module, loader, optimizer, device):
    model.train()
    total_loss = 0.0

    for data in loader:
        # data['ris', 'to', 'user'].edge_index = edge_index
        data = data.to(device)
        # print("一个batch的g_trans：", data.g_trans)
        # print("一个batch的H：", data.H)
        # print("一个batch的h：", data.h_trans)

        fi, w = model(data)
        loss = loss_module(data.H, data.h_trans, data.g_trans, w, fi)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += float(loss.item())
    return total_loss / len(loader)


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    # 让 cudnn 路径尽量确定性（会牺牲一点速度）
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

N = 16
N_T = 8
seed = 42
set_seed(seed)

# 控制是否使用全0作为用户节点特征的开关（True：全0，False：使用直达信道特征）
USE_ZERO_USER_FEATURE = True

train_path = "../data/train_data/demo_K4_count80000.npy"
val_path = "../data/val_data/demo_K4_count10000.npy"
test_path = "../data/test_data/demo_K4_count10000.npy"

row_data = torch.from_numpy(np.load(train_path))
print("训练集数据", row_data.shape)
# 因为现在数据拼接了 h (K列) 和 g (K列)，总列数是 N_T + 2*K
K = (row_data.shape[2] - N_T) // 2
print(f"用户数：{K}")

train_dataset = RISGraphDataset(row_data, K, N, N_T, use_zero_user_feature=USE_ZERO_USER_FEATURE)
train_loader = DataLoader(
    train_dataset,
    batch_size=8,  # todo:参数
    shuffle=True,
)

val_row_data = torch.from_numpy(np.load(val_path))
val_dataset = RISGraphDataset(val_row_data, K, N, N_T, use_zero_user_feature=USE_ZERO_USER_FEATURE)
val_loader = DataLoader(
    val_dataset,
    batch_size=8,
    shuffle=False,
)

test_row_data = torch.from_numpy(np.load(test_path))
test_dataset = RISGraphDataset(test_row_data, K, N, N_T, use_zero_user_feature=USE_ZERO_USER_FEATURE)
test_loader = DataLoader(
    test_dataset,
    batch_size=8,
    shuffle=False,
)

# device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
device = torch.device('cpu')
model = RISGNN(nt=N_T, edge_dim=2, hidden_dim=64, msg_dim=64, num_layers=2, pmax_dbm=40.0).to(device)
loss_module = maxSumRateLoss(sigma_dbm=-120.0).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

ckpt_dir = "./checkpoints"
os.makedirs(ckpt_dir, exist_ok=True)
ckpt_path = os.path.join(ckpt_dir, f"best_model_K{K}.pt")

best_val_loss = float("inf")
epochs = 20
for epoch in range(epochs):
    train_loss = train_one_epoch(model, loss_module, train_loader, optimizer, device)
    val_loss = validate(model, loss_module, val_loader, device)
    print(f"epoch {epoch}, train_loss={train_loss:.4f}, val_loss={val_loss:.4f}")

    if val_loss < best_val_loss:
        best_val_loss = val_loss
        torch.save(model.state_dict(), ckpt_path)
        print(f"保存当前最优模型到: {ckpt_path}")

if os.path.exists(ckpt_path):
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    print(f"加载最优模型权重: {ckpt_path}")
test_loss = test_model(model, loss_module, test_loader, device)
print(f"测试集 loss={test_loss:.4f}")