import torch
from torch_geometric.data import Data, HeteroData
from torch.utils.data import Dataset

class RISGraphDataset(Dataset):
    def __init__(self, row_datas, K, N = 10, N_T = 16, use_zero_user_feature=False):
        self.row_datas = row_datas
        self.K = K
        self.N = N
        self.NT = N_T
        self.use_zero_user_feature = use_zero_user_feature

    def __len__(self):
        return len(self.row_datas)

    def __getitem__(self, idx):
        row_data = self.row_datas[idx]
        data = build_heterodata_from_np(row_data, self.K, self.N, self.NT, self.use_zero_user_feature)
        data.H, data.h_trans, data.g_trans = get_channel(row_data, self.K, self.N, self.NT)
        # print("一个index的data形状：", data)
        return data

def get_channel(row_data, K, N = 10, N_T = 16):
    H = row_data[:, 0:N_T].unsqueeze(0).to(torch.complex64)
    h_trans = row_data[:, N_T: N_T + K].conj().transpose(0, 1).unsqueeze(0).to(torch.complex64)
    # 取出基站到用户的直达信道，提取前 N_T 行
    g_trans = row_data[:N_T, N_T + K: N_T + 2 * K].conj().transpose(0, 1).unsqueeze(0).to(torch.complex64)
    # print("一个样本的信道shape：", H.shape, h_trans.shape, g_trans.shape)

    return H, h_trans, g_trans

def build_heterodata_from_np(row_data,K , N = 10, N_T = 16, use_zero_user_feature=False):

    #构建节点信息（复数将实部和虚步拆开）
    data = HeteroData()
    
    if use_zero_user_feature:
        g_Node = torch.zeros((K, N_T * 2))
    else:
        # 提取直达信道 g 作为 user 节点的初始特征
        g_trans = row_data[:N_T, N_T + K: N_T + 2 * K].conj().transpose(0, 1).resolve_conj() # shape: (K, N_T)
        g_Node = torch.view_as_real(g_trans).reshape((K, N_T * 2))

    N_Node = row_data[:, 0:N_T]
    N_Node = torch.view_as_real(N_Node)
    N_Node= N_Node.reshape((N, N_T * 2))
    # print("N节点的形状", N_Node.shape)

    #构建边特征 edge * 2 ，复数同上处理
    edge_attr = torch.flatten(row_data[:,N_T : N_T + K])
    edge_attr = edge_attr.reshape(-1, 1)
    edge_attr = torch.view_as_real(edge_attr)
    edge_attr = edge_attr.reshape((K * N, 2))

    ris_idx = torch.arange(N).view(-1, 1).repeat(1, K).reshape(-1)
    user_idx = torch.arange(K).view(-1, 1).repeat(N, 1).reshape(-1)
    edge_index = torch.stack([ris_idx, user_idx])
    # print("edge_index", edge_index)


    data['ris'].x = N_Node.float()
    data['user'].x = g_Node.float()
    data['ris', 'to', 'user'].edge_attr = edge_attr.float()
    data['ris', 'to', 'user'].edge_index = edge_index
    # print("K个K个平铺得到的边attr",data['ris', 'to', 'user'].edge_attr.shape)
    # print("边索引",data['ris', 'to', 'user'].edge_index)

    return data

# def custom_collate_fn(batch):
#     batch_data = HeteroData()
#
#     # 堆叠成 (batch_size, N, NT) 维度（如 3,10,16），而非拼接成 (30,16)
#     batch_data.H = torch.stack( [data.H for data in batch], dim=0)  # 核心：用 stack 替代默认的 cat
#     batch_data.h_trans = torch.stack( [data.h_trans for data in batch], dim=0)
#     batch_data.g_trans = torch.stack( [data.g_trans for data in batch], dim=0)
#
#     batch_data['ris'].x = torch.stack([data['ris'].x  for data in batch], dim=0)
#     batch_data['user'].x  = torch.stack([data['user'].x for data in batch], dim=0)
#     batch_data['ris', 'to', 'user'].edge_attr = torch.stack([data['ris', 'to', 'user'].edge_attr for data in batch], dim=0)
#     batch_data['ris', 'to', 'user'].edge_index = torch.stack([data['ris', 'to', 'user'].edge_index for data in batch], dim=0)
#
#     return batch_data
