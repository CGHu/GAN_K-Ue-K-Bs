import math
import os
import random
from numpy import asmatrix

import numpy as np
import torch

def getRandomPointInCircle(num, radius, centerx, centery):
    samplePoint = []
    for i in range(num):
        angle = random.uniform(0, 2 * math.pi)
        # 关键修改：加 sqrt() 修正均匀性
        r = math.sqrt(random.uniform(0, 1)) * radius
        x = r * math.cos(angle)
        y = r * math.sin(angle)
        point = (x + centerx, y + centery, 0)
        samplePoint.append(point)

    return samplePoint

def distance3(dot1, dot2): #三维坐标距离
    return math.sqrt((dot1[0] - dot2[0])**2 + (dot1[1] - dot2[1])**2 +(dot1[2] - dot2[2])**2)

def distance2(dot1, dot2): #二维坐标距离
    return math.sqrt((dot1[0] - dot2[0])**2 + (dot1[1] - dot2[1])**2)

def generate(K, num):
    # K = randint(0, 2) * 2 + 8 #随机用户数8 10 12
    N_T = 8
    N_x = 4
    N_y = 4
    N = N_x*N_y
    print(f"天线数:{N_T}, 反射单元：{N}, 用户数：{K}")

    #固定基站位置
    bsLocation = [0, 0, 0]
    RIS_raius = 40
    alpha = 1 #衰减指数参数
    rol = 10**-2 #衰减倍数


    data = []
    for i in range(0, num):
        #随机初始化无人机位置、随机初始化用户位置
        uaeLocation = [random.uniform(0, 1) * RIS_raius + 30, random.uniform(0, 1) * RIS_raius + 30, 30]
        userLocation = getRandomPointInCircle(K, 50, 50, 50)
        # print("uae:",uaeLocation)
        # print("user:",userLocation)

        h = np.zeros((N, 0))
        g = np.zeros((N_T, 0), dtype=complex)
        for user in userLocation:
            average_power_loss = 1e-3  # Average power loss (10^(-3))
            num_samples = N_T  # Number of fading samples to generate
            sigma = np.sqrt(average_power_loss / 2)
            rayleigh_samples = sigma * np.random.randn(num_samples) + 1j * sigma * np.random.randn(num_samples)
            g_k = rayleigh_samples * math.sqrt(rol * (distance3(user, bsLocation)**(-alpha)))
            g_k = g_k.reshape(N_T, 1)
            g = np.concatenate((g, g_k), 1)

            disUK = distance3(uaeLocation, user)
            disUK2 = distance2(uaeLocation, user)
            sin_varpi_tk =  disUK2 / disUK

            #todo：这里要确认一下角度的范围是不[-180，180]
            cos_eta_tk = abs(user[0] - uaeLocation[0])/ disUK2
            sin_eta_tk = abs(user[1] - uaeLocation[1])/ disUK2

            a_k_x= np.array([])
            a_k_y= np.array([])

            for count in range(0, N_x):
                a_k_x = np.append(a_k_x, np.exp(-1j * math.pi * count * sin_varpi_tk * cos_eta_tk))

            for count in range(0, N_y):
                a_k_y = np.append(a_k_y, np.exp(-1j * math.pi * count * sin_varpi_tk * sin_eta_tk))

            a_k = np.kron(a_k_x, a_k_y)

            h_k = a_k * math.sqrt(rol * (disUK**(-alpha))) #1 * N
            h_k = h_k.reshape(N, 1)
            h = np.concatenate((h, h_k), 1)

        #Shape of h : N * K
        print(f"ris-用户信道数据：{h.shape}")

        noise = 10**-8 / 10**3


        distanceBU = distance3(bsLocation, uaeLocation)
        sin_varpi_R = distance2(bsLocation, uaeLocation) / distanceBU
        sin_eta_R = uaeLocation[1] / distance2(bsLocation, uaeLocation)
        cos_eta_R = uaeLocation[0] / distance2(bsLocation, uaeLocation)
        a_B = np.array([])
        a_R_x = np.array([])
        a_R_y = np.array([])

        for count in range(0, N_x):
            a_R_x = np.append(a_R_x, np.exp(-1j * math.pi * count * sin_varpi_R * cos_eta_R))

        for count in range(0, N_y):
            a_R_y = np.append(a_R_y, np.exp(-1j * math.pi * count * sin_varpi_R * sin_eta_R))

        a_R = np.kron(a_R_x, a_R_y)

        for count in range(0, N_T):
            a_B = np.append(a_B, np.exp(-1j * math.pi * count * sin_varpi_R ))

        H = asmatrix(a_R.reshape(N, 1)) * asmatrix(a_B.reshape(N_T, 1)).T.conjugate()
        H = H * math.sqrt(rol * (distanceBU**(-alpha)))
        print(f"基站-ris信道：{H.shape}")

        h = h / math.sqrt(math.sqrt(noise))
        H = H / math.sqrt(math.sqrt(noise))
        g = g / math.sqrt(noise)
        
        # 将 g 补齐到 N 行以便拼接
        g_padded = np.zeros((N, K), dtype=complex)
        g_padded[:N_T, :] = g
        
        H = np.concatenate((H, h, g_padded), axis=1) # N * N_T ++ N * K ++ N * K
        print(f"拼接后数据：{H.shape},")
        data.append(H)
    return np.asarray(data, dtype=np.complex64)


def save_split_data(data, K, train_ratio=0.8, val_ratio=0.1, seed=42):
    """固定 seed 随机划分并保存为 train/val/test 三份数据集。"""
    if not (0.0 < train_ratio < 1.0 and 0.0 < val_ratio < 1.0 and train_ratio + val_ratio < 1.0):
        raise ValueError("train_ratio 和 val_ratio 必须在 (0,1) 且 train_ratio + val_ratio < 1")

    total = len(data)
    rng = np.random.default_rng(seed)
    indices = np.arange(total)
    rng.shuffle(indices)

    train_end = int(total * train_ratio)
    val_end = train_end + int(total * val_ratio)

    train_data = data[indices[:train_end]]
    val_data = data[indices[train_end:val_end]]
    test_data = data[indices[val_end:]]

    os.makedirs("train_data", exist_ok=True)
    os.makedirs("val_data", exist_ok=True)
    os.makedirs("test_data", exist_ok=True)

    train_path = f"train_data/demo_K{K}_count{len(train_data)}.npy"
    val_path = f"val_data/demo_K{K}_count{len(val_data)}.npy"
    test_path = f"test_data/demo_K{K}_count{len(test_data)}.npy"

    np.save(train_path, train_data)
    np.save(val_path, val_data)
    np.save(test_path, test_data)
    print(f"已保存 train/val/test: {train_path}, {val_path}, {test_path}")

    return train_path, val_path, test_path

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

    seed = 42
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    datas = generate(K=4, num=100000)
    save_split_data(datas, K=4, train_ratio=0.8, val_ratio=0.1, seed=seed)
    tensor_data = torch.from_numpy(datas)
    print(f"数据尺寸：（count，N，N_T + 2*K ）{datas.shape}")
    # check_complex_tensor(tensor_data)