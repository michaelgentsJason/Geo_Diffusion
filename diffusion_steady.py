import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm


class Diffusion:
    def __init__(self, noise_steps=1000, beta_start=1e-4, beta_end=0.02,
                 img_size=(64, 128), channel=1, device="cuda"):
        self.noise_steps = noise_steps
        self.beta_start = beta_start
        self.beta_end = beta_end
        self.channel = channel
        self.img_size = img_size
        self.device = device

        self.beta = self.prepare_noise_schedule().to(device)
        self.alpha = 1. - self.beta
        self.alpha_hat = torch.cumprod(self.alpha, dim=0)

    def prepare_noise_schedule(self):
        return torch.linspace(self.beta_start, self.beta_end, self.noise_steps)

    def noise_images(self, x, t):
        sqrt_alpha_hat = torch.sqrt(self.alpha_hat[t])[:, None, None, None]
        sqrt_one_minus_alpha_hat = torch.sqrt(1 - self.alpha_hat[t])[:, None, None, None]
        noise = torch.randn_like(x)
        return sqrt_alpha_hat * x + sqrt_one_minus_alpha_hat * noise, noise

    def sample_timesteps(self, n):
        return torch.randint(low=0, high=self.noise_steps, size=(n,))

    def compute_loss(self, model, x_0, t, mask=None):
        x_t, noise = self.noise_images(x_0, t)
        predicted_noise = model(x_t, t)

        if mask is not None:
            loss = ((predicted_noise - noise) ** 2 * mask).sum() / mask.sum()
        else:
            loss = F.mse_loss(predicted_noise, noise)

        return loss

    @torch.no_grad()
    def sample(self, model, n, mask=None, zeta_ka=None):
        model.eval()
        x = torch.randn((n, self.channel, *self.img_size), device=self.device)

        for i in tqdm(reversed(range(1, self.noise_steps)), position=0):
            t = (torch.ones(n) * i).long().to(self.device)
            t_prev = (torch.ones(n) * (i - 1)).long().to(self.device)

            alpha = self.alpha[t][:, None, None, None]
            alpha_hat = self.alpha_hat[t][:, None, None, None]
            alpha_hat_prev = self.alpha_hat[t_prev][:, None, None, None]
            beta = self.beta[t][:, None, None, None]

            predicted_noise = model(x, t)

            mean = 1 / torch.sqrt(alpha) * (
                x - ((1 - alpha) / torch.sqrt(1 - alpha_hat)) * predicted_noise
            )
            noise = torch.randn_like(x) if i > 1 else torch.zeros_like(x)

            x = mean + torch.sqrt(beta) * noise

            if mask is not None:
                x = x * mask

        return x


def train(args):
    import os
    from datetime import datetime
    from torch import optim
    import logging

    logging.basicConfig(
        format="%(asctime)s - %(levelname)s: %(message)s",
        level=logging.INFO,
        datefmt="%I:%M:%S"
    )

    device = args.device
    os.makedirs("models_steady", exist_ok=True)

    from dataset_steady import get_dataloader
    from unet_steady import UNet

    train_loader, test_loader = get_dataloader(
        data_path='processed/steady_seepage_data.npz',
        batch_size=args.batch_size,
        channel=args.channel
    )

    model = UNet(
        in_channels=args.in_channels,
        out_classes=args.in_channels,
        init_feat_channels=args.dim,
        time_dim=args.time_dim,
        device=device
    ).to(device)

    optimizer = optim.AdamW(model.parameters(), lr=args.lr)
    diffusion = Diffusion(
        noise_steps=args.noise_steps,
        img_size=args.img_size,
        channel=args.in_channels,
        device=device
    )

    n_train = len(train_loader.dataset)

    logging.info(f"Starting training: {n_train} samples, {args.epochs} epochs")

    for epoch in range(args.epochs):
        model.train()
        total_loss = 0
        num_batches = 0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{args.epochs}")
        for batch_idx, (images, mask) in enumerate(pbar):
            images = images.to(device)
            mask = mask.to(device)

            t = diffusion.sample_timesteps(images.shape[0]).to(device)
            loss = diffusion.compute_loss(model, images, t, mask)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            num_batches += 1

            pbar.set_postfix({'loss': f'{loss.item():.6f}'})

        avg_loss = total_loss / num_batches
        logging.info(f"Epoch {epoch+1}/{args.epochs}, Avg Loss: {avg_loss:.6f}")

        if (epoch + 1) % args.save_every == 0:
            ckpt_path = f"models_steady/ckpt_epoch{epoch+1}.pt"
            torch.save(model.state_dict(), ckpt_path)
            logging.info(f"Model saved to {ckpt_path}")

    final_path = "models_steady/ckpt_final.pt"
    torch.save(model.state_dict(), final_path)
    logging.info(f"Training complete! Final model saved to {final_path}")


def launch():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--batch_size', type=int, default=8)
    parser.add_argument('--epochs', type=int, default=1000)
    parser.add_argument('--dim', type=int, default=32)
    parser.add_argument('--time_dim', type=int, default=256)
    parser.add_argument('--noise_steps', type=int, default=1000)
    parser.add_argument('--in_channels', type=int, default=1)
    parser.add_argument('--channel', type=str, default='ksat_only')
    parser.add_argument('--img_size', type=tuple, default=(64, 128))
    parser.add_argument('--lr', type=float, default=2e-4)
    parser.add_argument('--save_every', type=int, default=100)
    parser.add_argument('--device', type=str, default='cuda')
    args = parser.parse_args([])
    train(args)


if __name__ == '__main__':
    launch()
