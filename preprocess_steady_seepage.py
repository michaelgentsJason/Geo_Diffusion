import scipy.io as sio
import numpy as np
from scipy.interpolate import griddata
import os

print("="*60)
print("稳态渗流数据预处理脚本")
print("="*60)

raw_input_dir = 'raw_input'
processed_dir = 'processed'
os.makedirs(processed_dir, exist_ok=True)

print("\n[Step 1] 加载原始数据...")
ksat = sio.loadmat(f'{raw_input_dir}/Ksat.mat')['Ksat']
pwp = sio.loadmat(f'{raw_input_dir}/PWP_FEM_node.mat')['PWP_FEM_node']
coord = sio.loadmat(f'{raw_input_dir}/Coord.mat')['Coord']
fem_coord = sio.loadmat(f'{raw_input_dir}/FEM_coordinates.mat')['FEM_coordinates']

print(f"  Ksat: {ksat.shape}, range [{ksat.min():.6f}, {ksat.max():.6f}]")
print(f"  PWP: {pwp.shape}, range [{pwp.min():.4f}, {pwp.max():.4f}]")
print(f"  Coord: {coord.shape}")
print(f"  FEM_coord: {fem_coord.shape}")

n_samples = ksat.shape[1]
print(f"  样本数量: {n_samples}")

print("\n[Step 2] 创建目标规则网格 (40, 100)...")
grid_x = np.linspace(0.5, 99.5, 100)
grid_y = np.linspace(0.5, 39.5, 40)
grid_xx, grid_yy = np.meshgrid(grid_x, grid_y)
print(f"  目标网格: {grid_xx.shape}")
print(f"  X范围: [{grid_x.min()}, {grid_x.max()}]")
print(f"  Y范围: [{grid_y.min()}, {grid_y.max()}]")

print("\n[Step 3] 将Ksat (3175点) 插值到规则网格 (40,100)...")
ksat_2d = np.zeros((n_samples, 40, 100))
valid_mask = np.zeros((40, 100), dtype=bool)

for i in range(n_samples):
    values = ksat[:, i]
    interpolated = griddata(
        coord,
        values,
        (grid_xx, grid_yy),
        method='linear',
        fill_value=0.0
    )
    ksat_2d[i] = interpolated

valid_mask = ksat_2d[0] != 0
print(f"  有效点数: {valid_mask.sum()} / {40*100}")
print(f"  零填充点数: {(~valid_mask).sum()}")

print("\n[Step 4] 将PWP (3311点) 插值到规则网格 (40,100)...")
pwp_2d = np.zeros((n_samples, 40, 100))

for i in range(n_samples):
    values = pwp[:, i]
    interpolated = griddata(
        fem_coord,
        values,
        (grid_xx, grid_yy),
        method='linear',
        fill_value=0.0
    )
    pwp_2d[i] = interpolated

print(f"  PWP插值后范围: [{pwp_2d.min():.4f}, {pwp_2d.max():.4f}]")

print("\n[Step 5] 归一化到[-1, 1]...")
ksat_min, ksat_max = ksat_2d[:, valid_mask].min(), ksat_2d[:, valid_mask].max()
pwp_min, pwp_max = pwp_2d[:, valid_mask].min(), pwp_2d[:, valid_mask].max()

print(f"  Ksat 原始范围: [{ksat_min:.8f}, {ksat_max:.8f}]")
print(f"  PWP 原始范围: [{pwp_min:.4f}, {pwp_max:.4f}]")

ksat_norm = np.zeros_like(ksat_2d)
pwp_norm = np.zeros_like(pwp_2d)

ksat_norm[:, valid_mask] = 2 * (ksat_2d[:, valid_mask] - ksat_min) / (ksat_max - ksat_min) - 1
pwp_norm[:, valid_mask] = 2 * (pwp_2d[:, valid_mask] - pwp_min) / (pwp_max - pwp_min) - 1

print(f"  Ksat 归一化范围: [{ksat_norm[:, valid_mask].min():.4f}, {ksat_norm[:, valid_mask].max():.4f}]")
print(f"  PWP 归一化范围: [{pwp_norm[:, valid_mask].min():.4f}, {pwp_norm[:, valid_mask].max():.4f}]")

print("\n[Step 6] 划分训练集和测试集 (8:2)...")
n_train = int(n_samples * 0.8)
n_test = n_samples - n_train
print(f"  训练集: {n_train} 样本")
print(f"  测试集: {n_test} 样本")

train_indices = np.random.permutation(n_train)
test_indices = n_train + np.random.permutation(n_test)

print("\n[Step 7] 保存预处理结果...")

np.savez(f'{processed_dir}/steady_seepage_data.npz',
          ksat_2d_train=ksat_2d[:n_train],
          ksat_2d_test=ksat_2d[n_train:],
          pwp_2d_train=pwp_2d[:n_train],
          pwp_2d_test=pwp_2d[n_train:],
          ksat_norm_train=ksat_norm[:n_train],
          ksat_norm_test=ksat_norm[n_train:],
          pwp_norm_train=pwp_norm[:n_train],
          pwp_norm_test=pwp_norm[n_train:],
          valid_mask=valid_mask,
          ksat_min=ksat_min, ksat_max=ksat_max,
          pwp_min=pwp_min, pwp_max=pwp_max,
          grid_x=grid_x, grid_y=grid_y,
          train_indices=train_indices,
          test_indices=test_indices)

print(f"  保存到: {processed_dir}/steady_seepage_data.npz")

print("\n[Step 8] 数据统计验证...")
print(f"  Ksat 训练集均值: {ksat_norm[:n_train, valid_mask].mean():.4f}")
print(f"  Ksat 训练集标准差: {ksat_norm[:n_train, valid_mask].std():.4f}")
print(f"  PWP 训练集均值: {pwp_norm[:n_train, valid_mask].mean():.4f}")
print(f"  PWP 训练集标准差: {pwp_norm[:n_train, valid_mask].std():.4f}")

print("\n" + "="*60)
print("预处理完成!")
print("="*60)