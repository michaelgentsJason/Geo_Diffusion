import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('TkAgg')
import numpy as np
import torch, os, h5py
from modules import UNet
from KADM_inverse import Diffusion
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib import cm


# seed = 42  #
# random.seed(seed)
# np.random.seed(seed)
# torch.manual_seed(seed)
# torch.cuda.manual_seed(seed)
# torch.cuda.manual_seed_all(seed)

device = "cuda:0"
channel = 6
model = UNet(channel, channel)
model = model.to(device)
diffusion = Diffusion(img_size=64, channel=channel, device=device)

model_index = 800
ckpt = torch.load("ckpt{}.pt".format(model_index))
model.load_state_dict(ckpt)

if not os.path.exists('./inverse/'):
    os.makedirs('./inverse/')

fname = 'dataset_test.h5'
hf = h5py.File(fname, 'r')
perm_test = hf['k_test'][:]
h_test = hf['h_test'][:]
hf.close()

test_index = 0  #
k_true = perm_test[test_index:test_index+1, 0]
h_true = h_test[test_index:test_index+1]

x = np.arange(3, 61, 8)
y = np.arange(3, 61, 8)
X, Y = np.meshgrid(x, y)
# Combine into grid points
grid_points = np.c_[X.ravel(), Y.ravel()]
print(len(grid_points)/64/64)

x_array = np.zeros((20, 6, 64, 64))
delta = 0.005
for m in range(len(x_array)):
    print(m)
    zeta_obs_h = 600 # default
    zeta_KA = 300  # default
    x = diffusion.sample(model, 1, h_true, zeta_obs_h, zeta_KA, delta, grid_points)
    x = x.clamp(-1, 1).detach().cpu().numpy()
    x_array[m:m+1] = x
x = x_array

# 设置分段数
num_segments = 10  # 9
# 获取 coolwarm 配色并生成离散版本
original_cmap = cm.get_cmap('coolwarm', num_segments)
discrete_cmap = ListedColormap(original_cmap(np.linspace(0, 1, num_segments)))
# 定义边界
bounds = np.linspace(200, 205, num_segments + 1)
norm = BoundaryNorm(bounds, discrete_cmap.N)

max_min = np.loadtxt('max_min.txt')

for i in range(len(x)):
    perm_pred_i = max_min[1] + (max_min[0] - max_min[1]) / 2 * (x[i, 0] + 1)
    plt.figure()
    plt.imshow(perm_pred_i, interpolation='quadric', cmap='RdBu_r')
    plt.colorbar()
    plt.savefig('inverse/perm_pred_{}.png'.format(i+1))
    plt.close()

perm_norm = np.mean(x[:, 0], 0)
perm_pred = max_min[1] + (max_min[0]-max_min[1]) / 2 * (perm_norm + 1)
plt.figure()
plt.imshow(perm_pred, interpolation='quadric', cmap='RdBu_r')
plt.colorbar()
plt.savefig('inverse/perm_pred.png')
plt.close()

perm_std = np.std(max_min[1] + (max_min[0]-max_min[1]) / 2 * (x[:, 0] + 1), 0)
plt.figure()
plt.imshow(perm_std, interpolation='quadric', cmap='RdBu_r')
plt.colorbar()
plt.savefig('inverse/perm_std.png')
plt.close()

perm_true = max_min[1] + (max_min[0]-max_min[1]) / 2 * (k_true[0] + 1)
plt.figure()
plt.imshow(perm_true, interpolation='quadric', cmap='RdBu_r')
plt.colorbar()
plt.savefig('inverse/perm_true.png')
plt.close()

plt.figure()
plt.imshow(np.abs(perm_true-perm_pred), cmap='RdBu_r', vmin=0, vmax=1)
plt.colorbar()
plt.savefig('inverse/perm_error.png')
plt.close()

h_norm = np.mean(x[:, 1:], 0)  # , keepdims=True
h_pred = max_min[3] + (max_min[2]-max_min[3]) / 2 * (h_norm + 1)
time_list = np.arange(5)
for i in time_list:
    plt.figure()
    plt.imshow(h_pred[i], interpolation='quadric', cmap='coolwarm')
    plt.colorbar(boundaries=bounds, ticks=bounds)
    # plt.show()
    plt.savefig('inverse/h_pred_step{}.png'.format(i+1))
    plt.close()

h_true = max_min[3] + (max_min[2]-max_min[3]) / 2 * (h_true[0] + 1)
for i in time_list:
    plt.figure()
    plt.imshow(h_true[i], interpolation='quadric', cmap='coolwarm')
    plt.colorbar(boundaries=bounds, ticks=bounds)
    # plt.show()
    plt.savefig('inverse/h_true_step{}.png'.format(i+1))
    plt.close()

for i in time_list:
    plt.imshow(np.abs(h_true[i]-h_pred[i]), interpolation='quadric', cmap='coolwarm')
    plt.colorbar()
    # plt.show()
    plt.savefig('inverse/h_error_step{}.png'.format(i+1))
    plt.close()