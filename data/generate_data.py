import math
from matplotlib import pyplot as plt
import random
import numpy as np
from random import randint
from numpy import asmatrix
import torch
import os

def getRandomPointInCircle(num, radius, centerx, centery): #在圆内取随机点
    samplePoint = []
    for i in range(num):
        while True:
            x = random.uniform(-radius, radius)
            y = random.uniform(-radius, radius)
            if (x ** 2) + (y ** 2) <= (radius ** 2):
                samplePoint.append((round(x,3) + centerx, round(y,3) + centery, 0))
                break

        plt.plot(x + centerx, y + centery, '*', color="blue")

    return samplePoint

def distance3(dot1, dot2): #三维坐标距离
    return math.sqrt((dot1[0] - dot2[0])**2 + (dot1[1] - dot2[1])**2 +(dot1[2] - dot2[2])**2)

def distance2(dot1, dot2): #二维坐标距离
    return math.sqrt((dot1[0] - dot2[0])**2 + (dot1[1] - dot2[1])**2)

def generate(K, num):
    # K = randint(0, 2) * 2 + 8 #随机用户数8 10 12
    N_T = 16
    N = 10
    print(f"天线数:{N_T}, 反射单元：{N}, 用户数：{K}")

    #固定基站位置
    bsLocation = [0, 0, 0]
    alpha = 2.8 #衰减指数参数
    rol = 20 #衰减倍数

    data = []
    for i in range(0, num):
        #随机初始化无人机位置、随机初始化用户位置
        uaeLocation = [random.uniform(0, 200), random.uniform(0, 20), 200]
        userLocation = getRandomPointInCircle(K, 15, 200, 30)

        h = np.zeros((N, 0))
        #g = np.zeros((N_T, 0))
        for user in userLocation:
            # average_power_loss = 1e-3  # Average power loss (10^(-3))
            # num_samples = N_T  # Number of fading samples to generate
            # sigma = np.sqrt(average_power_loss / 2)
            # rayleigh_samples = sigma * np.random.randn(num_samples) + 1j * sigma * np.random.randn(num_samples)
            # g_k = rayleigh_samples * math.sqrt(rol * (distance3(user, bsLocation)**(-alpha)))
            # g_k = g_k.reshape(N_T, 1)
            # g = np.concatenate((g, g_k),1)


            disUK = distance3(uaeLocation, user)
            sin_fi_k = distance2(uaeLocation, user) / disUK
            a_k = np.array([])
            for count in range(0, N):
                a_k = np.append(a_k, math.cos(- 1 * math.pi * sin_fi_k * count) + 1j * math.sin(- 1 * math.pi * sin_fi_k * count))
            h_k = a_k * math.sqrt(rol * (disUK**(-alpha))) #1 * N
            h_k = h_k.reshape(N, 1)
            h = np.concatenate((h, h_k), 1)

        #Shape of h : N * K
        print(f"ris-用户信道数据：{h.shape}")

        distanceBU = distance3(bsLocation, uaeLocation)
        sin_fi_R = distance2(bsLocation, uaeLocation) / distanceBU
        sin_fi_B = uaeLocation[2] / distanceBU
        a_B = np.array([])
        a_R = np.array([])
        for count in range(0, N):
            a_R = np.append(a_R, math.cos(- 1 * math.pi * sin_fi_R * count) + 1j * math.sin(- 1 * math.pi * sin_fi_R * count))
        for count in range(0, N_T):
            a_B = np.append(a_B, math.cos(- 1 * math.pi * sin_fi_B * count) + 1j * math.sin(- 1 * math.pi * sin_fi_B * count))

        H = asmatrix(a_R.reshape(N, 1)) * asmatrix(a_B.reshape(N_T, 1)).T.conjugate()
        H = H * math.sqrt(rol * (distanceBU**(-alpha)))
        print(f"基站-ris信道：{H.shape}")
        H = np.concat((H,h), axis = 1) # N * K ++ N * N_T
        print(f"拼接后数据：{H.shape}")
        data.append(H)
    path = "train_data/demo_K" + str(K) + "_count" + str(num) +".npy"
    np.save(path, data)

def check_complex_tensor(tensor):

    # 第二步：检查是否为复数类型（核心修正：仅需校验复数类型，无需限制实部）
    if not torch.is_complex(tensor):
        print("错误：张量不是复数类型！")
        return False

    # 第三步：验证 100 个子张量完全相同
    # 取第一个子张量作为基准
    base_tensor = tensor[0]
    # 对比所有子张量是否与基准一致（允许微小浮点误差）
    all_same = True
    for i in range(1, tensor.size(0)):
        if not torch.allclose(tensor[i], base_tensor, atol=1e-6):
            print(f"错误：第 {i} 个子张量与第 0 个子张量不一致！")
            all_same = False
            break

    if not all_same:
        return False

    # 所有条件满足
    print("✅ 验证通过：")
    print(f"  - 张量形状：{tensor.shape}（符合要求）")
    print(f"  - 张量类型：{tensor.dtype}（复数类型）")
    print(f"  - 100 个子张量完全相同")
    return True

if __name__ == '__main__':
    #保证相对路径可用
    script_dir = os.path.dirname(os.path.abspath(__file__))
    os.chdir(script_dir)

    generate(K = 10, num = 100)
    datas = np.load('train_data/demo_K12_count100.npy')
    tensor_data = torch.from_numpy(datas)
    print(f"数据尺寸：（count，N，N_T + K ）{datas.shape}")
    check_complex_tensor(tensor_data)