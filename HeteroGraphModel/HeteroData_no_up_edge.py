import torch
import torch.nn as nn
from torch_geometric.nn import MessagePassing
from torch_geometric.data import HeteroData
from torch_geometric.utils import softmax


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
    def __init__(self, ris_dim, user_dim, edge_dim, msg_dim, out_dim, aggr='add'):
        super().__init__(aggr=aggr)
        if out_dim != user_dim:
            raise ValueError(f"RisToUserConv residual requires out_dim == user_dim, got {out_dim} vs {user_dim}")
        # 生成消息：concat(h_ris, edge_attr) -> msg
        self.msg_mlp = MLP(ris_dim + edge_dim, msg_dim, msg_dim)
        # 注意力分数：concat(h_user, h_ris, edge_attr) -> 标量 score
        self.attn_mlp = MLP(user_dim + ris_dim + edge_dim, msg_dim, 1)
        # 聚合后更新 USER 节点
        self.update_mlp = MLP(msg_dim, msg_dim, out_dim)
        self.latest_alpha = None

    def forward(self, h_ris, h_user, edge_index, edge_attr):
        # h_user 现在没有用到，预留接口以后扩展
        return self.propagate(
            edge_index,
            x_ris=h_ris,
            x_user=h_user,
            edge_attr=edge_attr,
            size=(h_ris.size(0), h_user.size(0))
        )

    def message(self, x_ris_j, x_user_i, edge_attr, index, ptr, size_i):
        # j 是源节点（这里是 ris）
        m = torch.cat([x_ris_j, edge_attr], dim=-1)
        msg = self.msg_mlp(m)

        attn_input = torch.cat([x_user_i, x_ris_j, edge_attr], dim=-1)
        score = self.attn_mlp(attn_input).squeeze(-1)
        alpha = softmax(score, index, ptr, size_i).unsqueeze(-1)
        # print("alphaRTU:", alpha.t())
        self.latest_alpha = alpha.detach()
        return alpha * msg

    def update(self, aggr_out, x_user):
        delta = self.update_mlp(aggr_out)
        return x_user + delta


class UserToRisConv(MessagePassing):
    """USER -> RIS 方向的消息传递"""
    def __init__(self, user_dim, ris_dim, edge_dim, msg_dim, out_dim, aggr='add'):
        super().__init__(aggr=aggr)
        if out_dim != ris_dim:
            raise ValueError(f"UserToRisConv residual requires out_dim == ris_dim, got {out_dim} vs {ris_dim}")
        self.msg_mlp = MLP(user_dim + edge_dim, msg_dim, msg_dim)
        self.attn_mlp = MLP(ris_dim + user_dim + edge_dim, msg_dim, 1)
        self.update_mlp = MLP(user_dim + msg_dim, msg_dim, out_dim)
        self.latest_alpha = None

    def forward(self, h_user, h_ris, edge_index, edge_attr):
        # 这里 edge_index 约定 row 0 = user, row 1 = ris
        return self.propagate(edge_index, x_user=h_user, x_ris=h_ris, edge_attr=edge_attr, size=(h_user.size(0), h_ris.size(0)))

    def message(self, x_user_j, x_ris_i, edge_attr, index, ptr, size_i):
        # j 是源节点（user）
        m = torch.cat([x_user_j, edge_attr], dim=-1)
        msg = self.msg_mlp(m)

        attn_input = torch.cat([x_ris_i, x_user_j, edge_attr], dim=-1)
        score = self.attn_mlp(attn_input).squeeze(-1)
        alpha = softmax(score, index, ptr, size_i).unsqueeze(-1)
        # print("alphaUTR:", alpha.t())
        self.latest_alpha = alpha.detach()
        return alpha * msg

    def update(self, aggr_out, x_ris):
        # 用原 ris 表示 + 聚合消息一起更新
        h = torch.cat([x_ris, aggr_out], dim=-1)
        delta = self.update_mlp(h)
        return x_ris + delta


# ========= 整体 GNN 模型 ========= #

class RISGNN(nn.Module):
    def __init__(
        self,
        nt,             # NT: 每个 RIS / USER 节点的原始特征维度
        edge_dim=2,     # 边特征维度（N*K 信道标量）
        hidden_dim=64,
        msg_dim=64,
        num_layers=2,   # 一共做几轮 RIS->user->RIS
        pmax_dbm=40.0,
        eps=1e-12,
    ):
        super().__init__()

        nt *= 2
        self.nt = nt
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.pmax = 10 ** ((pmax_dbm - 30.0) / 10.0)
        self.eps = eps

        # 1. 节点初始编码（RIS / USER 共用一套或用两套都行，这里给你两套）
        self.ris_init = MLP(nt, hidden_dim, hidden_dim)
        self.user_init = MLP(nt, hidden_dim, hidden_dim)

        # 2. 多轮 RIS->USER->RIS
        self.ris_to_user_layer = RisToUserConv(
                    ris_dim=hidden_dim,
                    user_dim=hidden_dim,
                    edge_dim=edge_dim,
                    msg_dim=msg_dim,
                    out_dim=hidden_dim,
                    aggr='add',
                )
        self.user_to_ris_layer = UserToRisConv(
                    user_dim=hidden_dim,
                    ris_dim=hidden_dim,
                    edge_dim=edge_dim,
                    msg_dim=msg_dim,
                    out_dim=hidden_dim,
                    aggr='add',
                )

        # 3. 输出头
        # 3.1 N 维向量：在每个 RIS 节点上输出 1 个标量
        self.ris_scalar_head = MLP(hidden_dim, hidden_dim, 1)

        # 3.2 K * NT 维向量
        # 对每个 user 输出 2*NT（实部 + 虚部）
        self.user_to_w = MLP(hidden_dim, hidden_dim, nt)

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
        # print("shape of h_ris:", h_ris.shape, h_user.shape)

        # 2) 多轮消息传递
        for l in range(self.num_layers):
            # 第半轮：RIS -> USER
            h_user = self.ris_to_user_layer(
                h_ris=h_ris,
                h_user=h_user,
                edge_index=edge_index_ru,
                edge_attr=edge_attr_ru,
            )

            # 第二半轮：USER -> RIS
            # 这里要把方向换一下：row0=user, row1=ris
            edge_index_ur = edge_index_ru.flip(0)
            h_ris = self.user_to_ris_layer(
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

        # print("reshape 图神经的输出 h_ris/h_user 形状:", h_ris.shape, h_user.shape)

        # 3) 输出
        # 3.1 N 维：逐 RIS 节点输出标量
        ris_scalar = self.ris_scalar_head(h_ris).squeeze(-1)
        fi_complex = torch.polar(torch.ones_like(ris_scalar), ris_scalar)
        fi_diag = torch.diag_embed(fi_complex)

        # 3.2 先输出每个 user 的实部/虚部，再组装成复数 W
        # h_user: [B, K, hidden_dim]
        # w_ri: [B, K, 2*NT] -> w: [B, K, NT] (complex) -> W: [B, NT, K]
        w_ri = self.user_to_w(h_user)
        nt = w_ri.size(-1) // 2
        w_real, w_imag = w_ri[..., :nt], w_ri[..., nt:]
        w = torch.complex(w_real, w_imag)
        w = w.permute(0, 2, 1).contiguous()

        # 在模型输出阶段显式投影到总功率约束集合，便于训练和推理保持一致。
        power = torch.sum((w * w.conj()).real, dim=(1, 2), keepdim=True)
        scale = torch.sqrt(
            torch.clamp(
                torch.as_tensor(self.pmax, device=w.device, dtype=power.dtype) / (power + self.eps),
                max=1.0
            )
        )
        w = w * scale
        # print("模型输出：",fi_diag.shape, w.shape)

        return fi_diag, w