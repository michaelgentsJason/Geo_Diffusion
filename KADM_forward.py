import torch
from tqdm import tqdm
import logging
import numpy as np
import torch.nn.functional as F


def tensor_time_diff(h, dt):
    h_ = h[0:-1, :, :, :]
    h__ = h[1:, :, :, :]
    ht = (h__ - h_) / dt
    return ht


def tensor_time_diff2(h, h_, dt):
    ht = (h - h_) / dt
    return ht


def cut_boun(u, nb):
    u_cut = u[:, :, nb:-nb, nb:-nb]
    return u_cut


###########################################
def diff_h(u, dx):
    u_l = u[:, :, :, 0:-2]
    u_c = u[:, :, :, 1:-1]
    u_r = u[:, :, :, 2:]

    diff_u_left = (u_c - u_l) / dx
    diff_u_right = (u_r - u_c) / dx
    return diff_u_left, diff_u_right


def diff_v(u, dy):
    u_l = u[:, :, 0:-2, :]
    u_c = u[:, :, 1:-1, :]
    u_u = u[:, :, 2:, :]

    diff_u_low = (u_c - u_l) / dy
    diff_u_up = (u_u - u_c) / dy
    return diff_u_low, diff_u_up


def harmonic_mean_h(k):
    k_l = k[:, :, :, 0:-2]
    k_c = k[:, :, :, 1:-1]
    k_r = k[:, :, :, 2:]

    mean_k_left = 2 * k_c * k_l / (k_c + k_l)
    mean_k_right = 2 * k_c * k_r / (k_c + k_r)

    return mean_k_left, mean_k_right


def harmonic_mean_v(k):
    k_l = k[:, :, 0:-2, :]
    k_c = k[:, :, 1:-1, :]
    k_u = k[:, :, 2:, :]

    mean_k_low = 2 * k_c * k_l / (k_c + k_l)
    mean_k_up = 2 * k_c * k_u / (k_c + k_u)

    return mean_k_low, mean_k_up


def get_KA_residual(k_pred, h_pred, device):
    """Return the residual of the governing equation. nx = ny = 64, nt = 10"""
    dx = 5
    dy = 5
    dt = 0.2
    Ss = 1e-4
    h_initial = torch.ones((1, 64, 64), device=device) * 200
    h_initial[:, :, 0] = 205
    h_all = torch.concat((h_initial, h_pred), 0)

    k = k_pred.unsqueeze(1)  # (1, 1, 64, 64)
    h = h_all.unsqueeze(1)  # (nt+1, 1, 64, 64)

    ht = tensor_time_diff(h, dt)  # (nt, 1, 64, 64)
    ht_image = cut_boun(ht, 1)  # (nt, 1, 62, 62)

    hx_l, hx_r = diff_h(h, dx)  # (nt+1, 1, 64, 62)
    kx_l, kx_r = harmonic_mean_h(torch.exp(k))  # (1, 1, 64, 62)
    xkhx = ((kx_r[:, :, 1:-1, :] * hx_r[:, :, 1:-1, :] - kx_l[:, :, 1:-1, :] * hx_l[:, :, 1:-1, :]) / dx)[1:]  # (nt, 1, 62, 62)

    hy_l, hy_r = diff_v(h, dy)  # (nt+1, 1, 62, 64)
    ky_l, ky_r = harmonic_mean_v(torch.exp(k))
    ykhy = ((ky_r[:, :, :, 1:-1] * hy_r[:, :, :, 1:-1] - ky_l[:, :, :, 1:-1] * hy_l[:, :, :, 1:-1]) / dy)[1:]

    # 计算残差
    residual = Ss * ht_image - xkhx - ykhy
    # f1 = torch.pow(residual, 2).mean()
    f1 = torch.norm(residual, 2) / (residual.shape[0] * residual.shape[1] * residual.shape[2] * residual.shape[3])
    # print(f1)

    # 计算D边界
    db_1 = torch.abs(h[1:, :, :, :1] - 205)
    db_2 = torch.abs(h[1:, :, :, -1:] - 200)
    f2 = torch.norm(db_1, 2) / (db_1.shape[0] * db_1.shape[1] * db_1.shape[2] * db_1.shape[3]) + \
         torch.norm(db_2, 2) / (db_2.shape[0] * db_2.shape[1] * db_2.shape[2] * db_2.shape[3])
    # print(f2)

    # 计算纽曼边界
    hxy_bu = -(ky_r[:, :, -1:, 1:-1] * hy_r[:, :, -1:, 1:-1]) / dy + (
            kx_r[:, :, -1:, :] * hx_r[:, :, -1:, :] - kx_l[:, :, -1:, :] * hx_l[:, :, -1:, :]) / dx
    hxy_bd = (ky_l[:, :, 0:1, 1:-1] * hy_l[:, :, 0:1, 1:-1]) / dy + (
            kx_r[:, :, 0:1, :] * hx_r[:, :, 0:1, :] - kx_l[:, :, 0:1, :] * hx_l[:, :, 0:1, :]) / dx
    nb_1 = hxy_bu[1:] - Ss * ht[:, :, -1:, 1:-1]
    nb_2 = hxy_bd[1:] - Ss * ht[:, :, 0:1, 1:-1]
    f3 = torch.norm(nb_1, 2) / (nb_1.shape[0] * nb_1.shape[1] * nb_1.shape[2] * nb_1.shape[3]) + \
         torch.norm(nb_2, 2) / (nb_2.shape[0] * nb_2.shape[1] * nb_2.shape[2] * nb_2.shape[3])

    return f1, f2, f3


def get_obs_loss(k_pred, k_true):
    """Return the loss of the Darcy Flow equation and the observation loss."""
    k_loss = k_pred - k_true
    return k_loss


class Diffusion:
    def __init__(self, noise_steps=1000, beta_start=1e-4, beta_end=0.02, img_size=64, channel=11, device="cuda"):
        self.noise_steps = noise_steps
        self.beta_start = beta_start
        self.beta_end = beta_end
        self.channel = channel

        self.beta = self.prepare_noise_schedule().to(device)
        self.alpha = 1. - self.beta
        # Returns the cumulative product of elements of input in the dimension dim.
        self.alpha_hat = torch.cumprod(self.alpha, dim=0)
        # self.alphas_hat_prev = F.pad(self.alpha_hat[:-1], (1, 0), value=1.)

        self.img_size = img_size
        self.device = device

    def prepare_noise_schedule(self):
        return torch.linspace(self.beta_start, self.beta_end, self.noise_steps)

    def noise_images(self, x, t):
        sqrt_alpha_hat = torch.sqrt(self.alpha_hat[t])[:,None, None, None]
        sqrt_one_minus_alpha_hat = torch.sqrt(1 - self.alpha_hat[t])[:, None, None, None]
        Ɛ = torch.randn_like(x)
        return sqrt_alpha_hat * x + sqrt_one_minus_alpha_hat * Ɛ, Ɛ

    def sample_timesteps(self, n):
        return torch.randint(low=0, high=self.noise_steps, size=(n,))

    def sample(self, model, n, k_GT=None, zeta_obs_k=150, zeta_ka=150):
        logging.info(f"Sampling {n} new images....")
        k_GT = torch.FloatTensor(k_GT).to(self.device)
        model.eval()
        x = torch.randn((n, self.channel, self.img_size, self.img_size)).to(self.device)
        for i in tqdm(reversed(range(self.noise_steps)), position=0):
            x_cur = x.detach().clone()
            x_cur.requires_grad = True

            t = (torch.ones(n) * i).long().to(self.device)
            model.eval()
            predicted_noise = model(x_cur, t)

            alpha = self.alpha[t][:, None, None, None]
            alpha_hat = self.alpha_hat[t][:, None, None, None]
            beta = self.beta[t][:, None, None, None]

            if i > 0:
                noise = torch.randn_like(x_cur)
            else:
                noise = torch.zeros_like(x_cur)

            mean = 1 / torch.sqrt(alpha) * (x_cur - ((1 - alpha) / (torch.sqrt(1 - alpha_hat))) * predicted_noise)
            x = mean + torch.sqrt(beta) * noise

            x_0 = torch.sqrt(1.0 / alpha_hat) * x_cur - torch.sqrt(1.0 / alpha_hat - 1) * predicted_noise

            k_pred = x_0[0, :1]
            h_pred = x_0[0, 1:]

            k_max, k_min = 4.2, -1
            h_max, h_min = 205, 200

            k_pred = k_min + (k_max - k_min) / 2 * (k_pred + 1)
            h_pred = h_min + (h_max - h_min) / 2 * (h_pred + 1)

            k_true = k_min + (k_max - k_min) / 2 * (k_GT + 1)

            k_loss = get_obs_loss(k_pred, k_true)
            L_obs = torch.norm(k_loss, 2) / (k_loss.shape[0] * k_loss.shape[1] * k_loss.shape[2])
            grad_x_cur_obs_k = torch.autograd.grad(outputs=L_obs, inputs=x_cur, retain_graph=True)[0]

            if i >= 200:
                x = x - zeta_obs_k * grad_x_cur_obs_k
            else:
                L_GE, L_NB, L_DB = get_KA_residual(k_pred, h_pred, device=self.device)  #
                grad_x_cur_GE = torch.autograd.grad(outputs=L_GE, inputs=x_cur, retain_graph=True)[0]
                grad_x_cur_DB = torch.autograd.grad(outputs=L_DB, inputs=x_cur, retain_graph=True)[0]
                grad_x_cur_NB = torch.autograd.grad(outputs=L_NB, inputs=x_cur)[0]
                # grad_x_cur_smooth = torch.autograd.grad(outputs=L_smooth, inputs=x_cur)[0]
                # print('GE')
                # print(torch.max(grad_x_cur_GE))
                # print('smooth')
                # print(torch.max(grad_x_cur_smooth))
                x = x - zeta_obs_k * grad_x_cur_obs_k - zeta_ka * grad_x_cur_GE - \
                    0.1 * zeta_ka * grad_x_cur_DB  - 0.1 * zeta_ka * grad_x_cur_NB

            if i == 5:
                return x_0

        return x