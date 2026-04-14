import numpy as np
import matplotlib.pyplot as plt
import matplotlib
import os
matplotlib.use('TkAgg')

print("可视化预处理结果...")

data = np.load('processed/steady_seepage_data.npz')

ksat_train = data['ksat_norm_train']
pwp_train = data['pwp_norm_train']
ksat_test = data['ksat_norm_test']
pwp_test = data['pwp_norm_test']
valid_mask = data['valid_mask']

print(f"训练集: {ksat_train.shape[0]} 样本")
print(f"测试集: {ksat_test.shape[0]} 样本")
print(f"有效掩码: {valid_mask.sum()} 点")

os.makedirs('processed/visualization', exist_ok=True)

for i in range(3):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    ksat_sample = ksat_train[i].copy()
    ksat_sample[~valid_mask] = np.nan

    pwp_sample = pwp_train[i].copy()
    pwp_sample[~valid_mask] = np.nan

    im0 = axes[0].imshow(ksat_sample, cmap='viridis', interpolation='bilinear')
    axes[0].set_title(f'Ksat Sample {i+1} (normalized)')
    axes[0].set_xlabel('X (100 points)')
    axes[0].set_ylabel('Y (40 points)')
    plt.colorbar(im0, ax=axes[0])

    im1 = axes[1].imshow(pwp_sample, cmap='coolwarm', interpolation='bilinear')
    axes[1].set_title(f'PWP Sample {i+1} (normalized)')
    axes[1].set_xlabel('X (100 points)')
    axes[1].set_ylabel('Y (40 points)')
    plt.colorbar(im1, ax=axes[1])

    plt.tight_layout()
    plt.savefig(f'processed/visualization/sample_{i+1}.png', dpi=150)
    plt.close()
    print(f"  保存 sample_{i+1}.png")

print("\n统计信息:")
print(f"  Ksat 范围: [{ksat_train[:, valid_mask].min():.4f}, {ksat_train[:, valid_mask].max():.4f}]")
print(f"  PWP 范围: [{pwp_train[:, valid_mask].min():.4f}, {pwp_train[:, valid_mask].max():.4f}]")

print("\n可视化完成! 图片保存在 processed/visualization/ 目录")