import torch
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('TkAgg')
import os
from tqdm import tqdm

from diffusion_steady import Diffusion
from unet_steady import UNet
from dataset_steady import get_dataloader


def remove_padding(x, pad_top=12, pad_left=14):
    if x.ndim == 3:
        x = x[0]
    return x[pad_top:pad_top+40, pad_left:pad_left+100]


def denormalize(x, min_val, max_val):
    return min_val + (max_val - min_val) / 2 * (x + 1)


def sample_unconditional(model_path, output_dir='steady_results', n_samples=5, device='cuda'):
    os.makedirs(output_dir, exist_ok=True)

    data = np.load('processed/steady_seepage_data.npz')
    valid_mask = data['valid_mask']
    ksat_min, ksat_max = data['ksat_min'], data['ksat_max']
    pwp_min, pwp_max = data['pwp_min'], data['pwp_max']

    print(f"Loading model from: {model_path}")
    model = UNet(in_channels=1, out_classes=1, init_feat_channels=32, device=device).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    diffusion = Diffusion(img_size=(64, 128), channel=1, device=device)

    pad_mask_2d = np.pad(valid_mask, ((12, 12), (14, 14)), mode='constant', constant_values=False)
    pad_mask = torch.from_numpy(pad_mask_2d).unsqueeze(0).float().to(device)

    print(f"Generating {n_samples} samples...")

    for i in tqdm(range(n_samples)):
        with torch.no_grad():
            generated = diffusion.sample(model, n=1, mask=pad_mask)
            generated = generated.squeeze().cpu().numpy()

        generated_cropped = remove_padding(generated)
        generated_denorm = denormalize(generated_cropped, ksat_min, ksat_max)

        fig, axes = plt.subplots(1, 2, figsize=(12, 5))

        gen_display = generated_denorm.copy()
        gen_display[~valid_mask] = np.nan

        im0 = axes[0].imshow(gen_display, cmap='viridis', interpolation='bilinear')
        axes[0].set_title(f'Generated Ksat Sample {i+1}')
        axes[0].set_xlabel('X')
        axes[0].set_ylabel('Y')
        plt.colorbar(im0, ax=axes[0])

        valid_gen = generated_denorm[valid_mask]
        axes[1].hist(valid_gen.flatten(), bins=50, alpha=0.7, label='Generated')
        axes[1].axvline(valid_gen.mean(), color='r', linestyle='--', label=f'Mean: {valid_gen.mean():.6f}')
        axes[1].set_title('Distribution of Generated Ksat (valid points)')
        axes[1].set_xlabel('Ksat value')
        axes[1].set_ylabel('Frequency')
        axes[1].legend()

        plt.tight_layout()
        plt.savefig(f'{output_dir}/sample_{i+1}.png', dpi=150)
        plt.close()
        print(f"  Saved sample_{i+1}.png")

    print(f"\nResults saved to: {output_dir}/")
    print("Done!")


def compare_with_truth(model_path, output_dir='steady_results', n_samples=3, device='cuda'):
    os.makedirs(output_dir, exist_ok=True)

    data = np.load('processed/steady_seepage_data.npz')
    valid_mask = data['valid_mask']
    ksat_min, ksat_max = data['ksat_min'], data['ksat_max']
    ksat_test = data['ksat_norm_test']

    print(f"Loading model from: {model_path}")
    model = UNet(in_channels=1, out_classes=1, init_feat_channels=32, device=device).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    diffusion = Diffusion(img_size=(64, 128), channel=1, device=device)

    pad_mask_2d = np.pad(valid_mask, ((12, 12), (14, 14)), mode='constant', constant_values=False)
    pad_mask = torch.from_numpy(pad_mask_2d).unsqueeze(0).float().to(device)

    test_indices = [0, 50, 100]

    for idx in test_indices:
        real_sample = ksat_test[idx]
        real_denorm = denormalize(real_sample, ksat_min, ksat_max)

        with torch.no_grad():
            gen_sample = diffusion.sample(model, n=1, mask=pad_mask)
            gen_sample = gen_sample.squeeze().cpu().numpy()
            gen_denorm = denormalize(remove_padding(gen_sample), ksat_min, ksat_max)

        fig, axes = plt.subplots(1, 3, figsize=(15, 5))

        real_display = real_denorm.copy()
        real_display[~valid_mask] = np.nan
        im0 = axes[0].imshow(real_display, cmap='viridis', interpolation='bilinear')
        axes[0].set_title(f'Ground Truth (test idx={idx})')
        plt.colorbar(im0, ax=axes[0])

        gen_display = gen_denorm.copy()
        gen_display[~valid_mask] = np.nan
        im1 = axes[1].imshow(gen_display, cmap='viridis', interpolation='bilinear')
        axes[1].set_title('Generated')
        plt.colorbar(im1, ax=axes[1])

        error = np.abs(real_denorm - gen_denorm)
        error_display = error.copy()
        error_display[~valid_mask] = np.nan
        im2 = axes[2].imshow(error_display, cmap='Reds', interpolation='bilinear')
        axes[2].set_title('Absolute Error')
        plt.colorbar(im2, ax=axes[2])

        valid_error = error[valid_mask]
        print(f"  Test idx {idx}: MAE = {np.mean(valid_error):.8f}, Max = {np.max(valid_error):.8f}")

        plt.tight_layout()
        plt.savefig(f'{output_dir}/comparison_idx{idx}.png', dpi=150)
        plt.close()
        print(f"  Saved comparison_idx{idx}.png")

    print(f"\nComparison results saved to: {output_dir}/")


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str, default='models_steady/ckpt_final.pt')
    parser.add_argument('--output', type=str, default='steady_results')
    parser.add_argument('--n_samples', type=int, default=5)
    parser.add_argument('--compare', action='store_true')
    parser.add_argument('--device', type=str, default='cuda')
    args = parser.parse_args()

    device = args.device if torch.cuda.is_available() else 'cpu'

    if args.compare:
        compare_with_truth(args.model, args.output, device=device)
    else:
        sample_unconditional(args.model, args.output, args.n_samples, device=device)