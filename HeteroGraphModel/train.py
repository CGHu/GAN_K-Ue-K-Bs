import numpy as np
from torch_geometric.loader import DataLoader
from Loss_func import *
from HeteroData_no_up_edge import *
from data.load_data import RISGraphDataset


def train_one_epoch(model, loss_module, loader, optimizer, device):
    model.train()
    total_loss = 0.0

    for data in loader:
        # data['ris', 'to', 'user'].edge_index = edge_index
        data = data.to(device)
        print("一个batch的data形状：", data)

        fi, w = model(data)
        loss = loss_module(data.H, data.h_trans, data.g_trans, w, fi)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += float(loss.item())
    return total_loss / len(loader)


row_data = torch.from_numpy(np.load("../data/train_data/demo_K12_count100.npy"))
print("原始数据", row_data.shape)

N = 16
N_T = 16
K = row_data.shape[2] - N_T
print(f"用户数：{K}")

train_dataset = RISGraphDataset(row_data, K, N, N_T)
train_loader = DataLoader(
    train_dataset,
    batch_size=2,  #todo:参数
    shuffle=False,
)
# device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
device = torch.device('cpu')
model = RISGNN(nt=N_T, edge_dim=2, hidden_dim=64, msg_dim=64, num_layers=2).to(device)
loss_module = maxSumRateLoss().to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

for epoch in range(2):
    loss = train_one_epoch(model, loss_module, train_loader, optimizer, device)
    print(f"epoch {epoch}, loss={loss:.4f}")