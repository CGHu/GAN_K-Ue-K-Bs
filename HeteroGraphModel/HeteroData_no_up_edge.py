import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import MessagePassing
from torch_geometric.data import HeteroData


class MLP(nn.Module):
    def __init__(self, in_dim, hidden_dim, out_dim, num_layers=2, activation=nn.ReLU):
        super().__init__()
        layers = []
        dims = [in_dim] + [hidden_dim] * (num_layers - 1) + [out_dim]
        for i in range(len(dims) - 1):
            layers.append(nn.Linear(dims[i], dims[i + 1]))
            if i < len(dims) - 2:
                layers.append(activation())
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


# ========= 一轮中的两个方向：RIS -> USER 和 USER -> RIS ========= #

class RisToUserConv(MessagePassing):
    """RIS -> USER 方向的消息传递
    edge_index: [2, E], row 0 = ris 索引, row 1 = user 索引
    h_ris:   [N_ris, d_ris]
    h_user:  [N_user, d_user]
    edge_attr: [E, d_edge]  (这里 d_edge = 1)
    """
    def __init__(self, ris_dim, edge_dim, msg_dim, out_dim, aggr='mean'):
        super().__init__(aggr=aggr)
        # 生成消息：concat(h_ris, edge_attr) -> msg
        self.msg_mlp = MLP(ris_dim + edge_dim, msg_dim, msg_dim)
        # 聚合后更新 USER 节点
        self.update_mlp = MLP(msg_dim, msg_dim, out_dim)

    def forward(self, h_ris, h_user, edge_index, edge_attr):
        # h_user 现在没有用到，预留接口以后扩展
        return self.propagate(
            edge_index,
            x_ris=h_ris,
            x_user=h_user,
            edge_attr=edge_attr,
            size=(h_ris.size(0), h_user.size(0))
        )

    def message(self, x_ris_j, edge_attr):
        # j 是源节点（这里是 ris）
        m = torch.cat([x_ris_j, edge_attr], dim=-1)
        return self.msg_mlp(m)

    def update(self, aggr_out):
        return self.update_mlp(aggr_out)


class UserToRisConv(MessagePassing):
    """USER -> RIS 方向的消息传递"""
    def __init__(self, user_dim, edge_dim, msg_dim, out_dim, aggr='mean'):
        super().__init__(aggr=aggr)
        self.msg_mlp = MLP(user_dim + edge_dim, msg_dim, msg_dim)
        self.update_mlp = MLP(user_dim + msg_dim, msg_dim, out_dim)

    def forward(self, h_user, h_ris, edge_index, edge_attr):
        # 这里 edge_index 约定 row 0 = user, row 1 = ris
        return self.propagate(edge_index, x_user=h_user, x_ris=h_ris, edge_attr=edge_attr, size=(h_user.size(0), h_ris.size(0)))

    def message(self, x_user_j, edge_attr):
        # j 是源节点（user）
        m = torch.cat([x_user_j, edge_attr], dim=-1)
        return self.msg_mlp(m)

    def update(self, aggr_out, x_ris):
        # 用原 ris 表示 + 聚合消息一起更新
        h = torch.cat([x_ris, aggr_out], dim=-1)
        return self.update_mlp(h)


# ========= 整体 GNN 模型 ========= #

class RISGNN(nn.Module):
    def __init__(
        self,
        nt,             # NT: 每个 RIS / USER 节点的原始特征维度
        edge_dim=2,     # 边特征维度（N*K 信道标量）
        hidden_dim=64,
        msg_dim=64,
        num_layers=2,   # 一共做几轮 RIS->user->RIS
    ):
        super().__init__()

        nt *= 2
        self.nt = nt
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        # 1. 节点初始编码（RIS / USER 共用一套或用两套都行，这里给你两套）
        self.ris_init = MLP(nt, hidden_dim, hidden_dim)
        self.user_init = MLP(nt, hidden_dim, hidden_dim)

        # 2. 多轮 RIS->USER->RIS
        self.ris_to_user_layers = nn.ModuleList()
        self.user_to_ris_layers = nn.ModuleList()
        for _ in range(num_layers):
            self.ris_to_user_layers.append(
                RisToUserConv(
                    ris_dim=hidden_dim,
                    edge_dim=edge_dim,
                    msg_dim=msg_dim,
                    out_dim=hidden_dim,
                    aggr='mean',
                )
            )
            self.user_to_ris_layers.append(
                UserToRisConv(
                    user_dim=hidden_dim,
                    edge_dim=edge_dim,
                    msg_dim=msg_dim,
                    out_dim=hidden_dim,
                    aggr='mean',
                )
            )

        # 3. 输出头
        # 3.1 N 维向量：在每个 RIS 节点上输出 1 个标量
        self.ris_scalar_head = MLP(hidden_dim, hidden_dim, 1)

        # 3.2 K * NT 维向量
        self.user_to_nt = MLP(hidden_dim, hidden_dim, (int) (nt / 2))

    def forward(self, data: HeteroData):
        """约定：
        data['ris'].x:   [N_ris, NT]
        data['user'].x:  [N_user, NT]
        data['ris', 'to', 'user'].edge_index: [2, E], row0=ris_idx, row1=user_idx
        data['ris', 'to', 'user'].edge_attr:  [E, edge_dim]
        自环如果需要，在构图阶段自己往 edge_index 和 edge_attr 里加。
        """
        x_ris = data['ris'].x        # [N_ris, NT]
        x_user = data['user'].x      # [N_user, NT]
        edge_index_ru = data['ris', 'to', 'user'].edge_index
        edge_attr_ru = data['ris', 'to', 'user'].edge_attr

        # 1) 节点初始编码
        h_ris = self.ris_init(x_ris)      # [N_ris, hidden_dim]
        h_user = self.user_init(x_user)  # [N_user, hidden_dim]
        print("shape of h_ris:", h_ris.shape, h_user.shape)

        # 2) 多轮消息传递
        for l in range(self.num_layers):
            # 第半轮：RIS -> USER
            h_user = self.ris_to_user_layers[l](
                h_ris=h_ris,
                h_user=h_user,
                edge_index=edge_index_ru,
                edge_attr=edge_attr_ru,
            )

            # 第二半轮：USER -> RIS
            # 这里要把方向换一下：row0=user, row1=ris
            edge_index_ur = edge_index_ru.flip(0)
            h_ris = self.user_to_ris_layers[l](
                h_user=h_user,
                h_ris=h_ris,
                edge_index=edge_index_ur,
                edge_attr=edge_attr_ru,
            )

        # 把 RIS 特征从 [30,32] 变回 [3,10,32]
        ris_ptr = data['ris'].ptr
        h_ris_list = []
        for i in range(len(ris_ptr) - 1):
            start = ris_ptr[i]
            end = ris_ptr[i + 1]
            h_ris_sample = h_ris[start:end]  # [10,32]
            h_ris_list.append(h_ris_sample)
        h_ris = torch.stack(h_ris_list, dim=0)  # [3,10,32]

        # 同理把 USER 特征从 [24,32] 变回 [3,8,32]
        user_ptr = data['user'].ptr
        h_user_list = []
        for i in range(len(user_ptr) - 1):
            start = user_ptr[i]
            end = user_ptr[i + 1]
            h_user_sample = h_user[start:end]  # [8,32]
            h_user_list.append(h_user_sample)
        h_user = torch.stack(h_user_list, dim=0)  # [3,8,32]

        print("reshape 图神经的输出 h_ris\h_user 形状:", h_ris.shape, h_user.shape)

        # 3) 输出
        # 3.1 N 维：逐 RIS 节点输出标量
        ris_scalar = self.ris_scalar_head(h_ris).squeeze(-1)
        fi_complex = torch.polar(torch.ones_like(ris_scalar), ris_scalar)
        fi_diag = torch.diag_embed(fi_complex)

        # 3.2 K * NT直接中每个user节点输出
        w = self.user_to_nt(h_user).to(torch.complex64)  # [K, NT]
        print("模型输出：",fi_diag.shape, w.shape)

        return fi_diag, w