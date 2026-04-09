import torch
import torch.nn as nn


class maxSumRateLoss(nn.Module):
    def __init__(self, sigma_dbm=-120.0, eps=1e-12):
        super().__init__()
        # self.sigma = 10 ** ((sigma_dbm - 30.0) / 10.0) # dBm -> W
        # self.sigma = 10 ** (-8-3)
        self.sigma = 1
        self.eps = eps

    def forward(self, H, h_trans, g_trans, w, fi):
        # print("损失函数计算：",h_trans.shape, fi.shape, H.shape, w.shape)

        # print((g_trans + torch.matmul(torch.matmul(h_trans, fi), H)).shape)
        x = (g_trans + torch.matmul(torch.matmul(h_trans, fi), H))

        # x: [B, K, NT], W: [B, NT, K] -> [B, K, K]
        user_get = torch.matmul(x, w)   # 结果（K, K），对角线上是期望信号功率项

        user_get = (user_get * user_get.conj()).real
        # print("mod_squared:", user_get.shape)

        sum_user_get = torch.sum(user_get, dim=2)
        real_user_get = torch.diagonal(user_get, dim1=1, dim2=2)

        # print("sum_user_get:", sum_user_get, sum_user_get.shape)
        # print("real_user_get:", real_user_get, real_user_get.shape)

        sigma = torch.as_tensor(self.sigma, device=user_get.device, dtype=user_get.dtype)
        # 4. 计算分子和分母
        numerator_batch = sum_user_get + sigma
        denominator_batch = sum_user_get - real_user_get + sigma

        # 5. 逐元素相除
        denominator_batch = denominator_batch.clamp_min(self.eps)
        result_batch = numerator_batch / denominator_batch

        result = torch.sum(torch.log2(result_batch), dim=1)
        # print("result_batch:", result)

        return -torch.mean(result)