import math
import torch
import torch.nn as nn
from sympy.matrices.kind import mat_mat_mul
from torch.nn.functional import relu_


class maxSumRateLoss(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, H, h_trans, g_trans, w, fi):
        print("损失函数计算：",h_trans.shape, fi.shape, H.shape, w.shape)

        print((g_trans + torch.matmul(torch.matmul(h_trans, fi), H)).shape)
        x = (g_trans + torch.matmul(torch.matmul(h_trans, fi), H))

        user_get = torch.matmul(x, w.transpose(1, 2))   #结果（k, k）,对角线上的是分子——实际收到的信号

        user_get = (user_get * user_get.conj()).real
        print("mod_squared:", user_get.shape)

        sum_user_get = torch.sum(user_get, dim=2)
        real_user_get = torch.diagonal(user_get, dim1=1, dim2=2)

        print("sum_user_get:", sum_user_get, sum_user_get.shape)
        print("real_user_get:", real_user_get, real_user_get.shape)

        sigma = 0
        # 4. 计算分子和分母
        numerator_batch = sum_user_get + sigma
        denominator_batch = sum_user_get - real_user_get + sigma

        # 5. 逐元素相除
        denominator_batch = denominator_batch.clamp_min(1e-10)
        result_batch = numerator_batch / denominator_batch

        result = torch.sum(torch.log2(result_batch), dim=1)
        print("result_batch:", result)

        return torch.mean(result)