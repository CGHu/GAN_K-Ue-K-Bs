只看代码的话，这个 `-1.5200` 其实非常“有指纹性”，它不像是随机收敛到了某个神秘常数，更像是模型掉进了一个**高度对称的塌缩解**。

## 核心结论

你的损失本质上是在做每个用户的 `log2(1 + SINR)` 求和，再取负号：

```15:56:HeteroGraphModel/Loss_func.py
def forward(self, H, h_trans, g_trans, w, fi):
    x = (g_trans + torch.matmul(torch.matmul(h_trans, fi), H))

    power = torch.sum((w * w.conj()).real, dim=(1, 2), keepdim=True)
    scale = torch.sqrt(
        torch.clamp(
            torch.as_tensor(self.pmax, device=w.device, dtype=power.dtype) / (power + self.eps),
            max=1.0
        )
    )
    w = w * scale

    user_get = torch.matmul(x, w)
    user_get = (user_get * user_get.conj()).real

    sum_user_get = torch.sum(user_get, dim=2)
    real_user_get = torch.diagonal(user_get, dim1=1, dim2=2)

    sigma = torch.as_tensor(self.sigma, device=user_get.device, dtype=user_get.dtype)
    numerator_batch = sum_user_get + sigma
    denominator_batch = sum_user_get - real_user_get + sigma

    denominator_batch = denominator_batch.clamp_min(self.eps)
    result_batch = numerator_batch / denominator_batch

    result = torch.sum(torch.log2(result_batch), dim=1)
    return -torch.mean(result)
```

如果模型输出的 10 个波束列向量几乎一样，即：

`w_1 ≈ w_2 ≈ ... ≈ w_10`

那么对任意用户 `k`，它看到的 10 个列的接收功率就会几乎一样。设每个都是 `a_k`，则：

- 分子 `= 10 a_k + sigma`
- 分母 `= 9 a_k + sigma`

又因为你的噪声功率设置得极小，`sigma_dbm=-120`，几乎可忽略，所以每个用户那一项就近似变成：

`log2(10 / 9)`

10 个用户求和：

`10 * log2(10/9) = 1.5200`

因此 loss 就是：

`-1.5200`

这和你的训练日志几乎一模一样。也就是说：

**`-1.52` 很可能正是“所有用户波束几乎塌成同一个波束”这个解的理论值。**

## 为什么这个模型特别容易塌到这个解

### 1. 用户节点初始特征全是 0，天生就很容易同质化

```22:55:data/load_data.py
def get_channel(row_data, K, N = 10, N_T = 16):
    H = row_data[:, 0:N_T].unsqueeze(0).to(torch.complex64)
    h_trans = row_data[:, N_T: N_T + K].conj().transpose(0, 1).unsqueeze(0).to(torch.complex64)
    g_trans = torch.zeros((K, N_T)).unsqueeze(0).to(torch.complex64)
    return H, h_trans, g_trans

def build_heterodata_from_np(row_data,K , N = 10, N_T = 16):
    data = HeteroData()
    g_Node = torch.zeros((K, N_T * 2))
    ...
    data['ris'].x = N_Node.float()
    data['user'].x = g_Node.float()
```

这里有两个很关键的点：

- `data['user'].x` 全 0
- `g_trans` 直接设成全 0

这意味着：
- 用户节点一开始没有任何自己的可区分信息
- 直达链路完全拿掉了，用户差异只能靠 RIS-user 边特征传进来

这会让 10 个用户在模型里非常“可交换”，非常容易学成一套几乎一样的表示，再输出几乎一样的 10 列 `w`。

### 2. 图结构是完全二部图，而且两次消息传递都在做 `mean` 聚合，强烈促成过平滑

```32:77:HeteroGraphModel/HeteroData_no_up_edge.py
class RisToUserConv(MessagePassing):
    def __init__(self, ris_dim, edge_dim, msg_dim, out_dim, aggr='mean'):
        super().__init__(aggr=aggr)
        self.msg_mlp = MLP(ris_dim + edge_dim, msg_dim, msg_dim)
        self.update_mlp = MLP(msg_dim, msg_dim, out_dim)

    def message(self, x_ris_j, edge_attr):
        m = torch.cat([x_ris_j, edge_attr], dim=-1)
        return self.msg_mlp(m)

    def update(self, aggr_out):
        return self.update_mlp(aggr_out)

class UserToRisConv(MessagePassing):
    def __init__(self, user_dim, edge_dim, msg_dim, out_dim, aggr='mean'):
        super().__init__(aggr=aggr)
        self.msg_mlp = MLP(user_dim + edge_dim, msg_dim, msg_dim)
        self.update_mlp = MLP(user_dim + msg_dim, msg_dim, out_dim)

    def message(self, x_user_j, edge_attr):
        m = torch.cat([x_user_j, edge_attr], dim=-1)
        return self.msg_mlp(m)

    def update(self, aggr_out, x_ris):
        h = torch.cat([x_ris, aggr_out], dim=-1)
        return self.update_mlp(h)
```

问题不在“能不能传信息”，而在“传完以后会不会把差异洗掉”：

- `RIS -> USER` 用的是 `mean`
- `USER -> RIS` 也用的是 `mean`
- 图还是全连接二部图，所有用户都从所有 RIS 收消息，所有 RIS 也都从所有用户收消息

这会让节点表示往“全局平均”方向靠。

更关键的是，`RisToUserConv.update()` 里**没有保留旧的 user 表示**，相当于用户状态每一轮都被聚合消息完全覆盖。这样用户之间那点本来就不强的差异，更容易在第一轮后就被抹平。

### 3. 最终 `w` 就是从用户表示直接映射出来的，所以用户表示一旦接近，10 列波束就会接近

```186:202:HeteroGraphModel/HeteroData_no_up_edge.py
ris_scalar = self.ris_scalar_head(h_ris).squeeze(-1)
fi_complex = torch.polar(torch.ones_like(ris_scalar), ris_scalar)
fi_diag = torch.diag_embed(fi_complex)

w_ri = self.user_to_w(h_user)
nt = w_ri.size(-1) // 2
w_real, w_imag = w_ri[..., :nt], w_ri[..., nt:]
w = torch.complex(w_real, w_imag)
w = w.permute(0, 2, 1).contiguous()

return fi_diag, w
```

这里 `w` 的第 `k` 列完全由第 `k` 个用户节点的 `h_user[k]` 决定。

所以只要 `h_user[0], ..., h_user[9]` 很像，最后 10 列 `w` 就会很像，损失立刻掉到刚才说的那个理论值 `-1.52`。

## 为什么 3000 和 10000 条数据都会这样

这不像数据量问题，更像**结构性塌缩**。

如果是数据不够，常见现象会是：

- 训练集继续下降
- 验证集不上升或波动
- 换更多数据会明显变

但你现在是：

- `epoch 0` 就已经接近 `-1.52`
- 训练和验证几乎一模一样
- 3000 和 10000 都一样

这说明不是“记不住数据”，而是模型一开始就非常容易掉进这个对称解，而且掉进去以后梯度也很难把它拉出来。

## 损失函数本身为什么也在帮助这种塌缩

### 1. `w` 在损失里被强制总功率归一化，导致模型只需要学方向，不需要学幅度

```21:30:HeteroGraphModel/Loss_func.py
power = torch.sum((w * w.conj()).real, dim=(1, 2), keepdim=True)
scale = torch.sqrt(
    torch.clamp(
        torch.as_tensor(self.pmax, device=w.device, dtype=power.dtype) / (power + self.eps),
        max=1.0
    )
)
w = w * scale
```

这一步会把总功率压到 `Pmax` 以内。结果是：

- 模型把 `w` 放大或缩小，本身没太大意义
- 只剩下“列与列之间怎么区分”是关键

可你的结构又恰好最容易让列变得相同，于是模型很容易停在“所有列差不多”的解上。

### 2. 噪声项太小，目标几乎退化成“纯干扰比”

`sigma_dbm=-120` 对应的噪声非常小。这样损失几乎只看：

`总功率 / 干扰功率`

而在“所有波束列一样”的情况下，这个比例天然就是 `K/(K-1)`，非常稳定。

换句话说，这个损失在你当前设定下，对那个塌缩解并不“讨厌”。

### 3. 没有任何机制鼓励不同用户的波束彼此分离

当前损失只关心 sum-rate，没有额外项去鼓励：

- 不同列 `w_k` 之间正交
- 不同用户 embedding 可分
- 注意力聚焦到不同用户

所以只要网络结构倾向于输出相似列，损失本身不会强力阻止。

## 还有一个很现实的问题：输入尺度可能太小，网络初期被 bias 主导

你的数据生成里，信道幅值大致是：

`sqrt(rol * d^{-alpha})`，其中 `rol = 1e-2`

```82:109:data/generate_data.py
h_k = a_k * math.sqrt(rol * (disUK**(-alpha)))
...
H = asmatrix(a_R.reshape(N, 1)) * asmatrix(a_B.reshape(N_T, 1)).T.conjugate()
H = H * math.sqrt(rol * (distanceBU**(-alpha)))
```

这类数值通常在 `1e-2` 量级甚至更小。你又没有做任何归一化，而 MLP 用的是默认 `Linear`：

- 用户输入本来就是全 0
- RIS 输入和边特征又很小
- 那么网络前期很容易主要由 bias 决定输出

一旦 bias 主导，10 个用户的表示天然更接近，塌缩就更容易发生。

## 所以，`-1.52` 对应的最可能代码层面解释

我按可能性排序，会是这几个因素叠加：

1. **用户分支塌缩**
   - 用户节点初始全 0
   - 双向 `mean` 聚合
   - `RisToUser` 不保留旧 user state
   - 结果是 10 个用户 embedding 很快接近一致

2. **输出波束列一致**
   - `user_to_w` 从近似一致的 user embedding 生成近似一致的 10 列 `w`
   - 于是每个用户看到“1 个期望 + 9 个同强度干扰”
   - 正好得到 `10 * log2(10/9) = 1.52`

3. **损失与参数设定让这个解非常稳定**
   - 噪声极小
   - 总功率归一化去掉了幅度自由度
   - 没有 diversity / orthogonality 约束

4. **输入尺度太小，进一步加剧常数化输出**
   - 小信道值 + 默认 bias
   - 训练从第一轮开始就已经靠近这个塌缩点

## 一句话判断

如果只根据你现在这套代码判断，我会认为：

**不是“数据量 3000 / 10000 不够”，而是模型结构和损失共同诱导出了“所有用户用几乎同一个波束”的对称塌缩解，而 `-1.5200` 正是这个塌缩解在 `K=10` 时的理论值。**

如果你愿意，我下一步可以继续只基于代码，进一步给你做两件事中的任意一件：

1. 精确指出“最该改的 3 个代码点”，按优先级排序。  
2. 直接给你推导出这个模型里哪些张量应该打印出来，才能最快验证“是否真的 10 列 `w` 已经几乎相同”。