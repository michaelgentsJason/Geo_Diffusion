import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
import h5py
import os

class SteadySeepageDataset(Dataset):
    def __init__(self, data_path, mode='train', channel='ksat_only'):
        super().__init__()
        self.data = np.load(data_path)
        self.mode = mode
        self.channel = channel

        if mode == 'train':
            self.ksat = self.data['ksat_norm_train']
            self.pwp = self.data['pwp_norm_train']
        else:
            self.ksat = self.data['ksat_norm_test']
            self.pwp = self.data['pwp_norm_test']

        self.valid_mask = self.data['valid_mask']
        self.n_samples = self.ksat.shape[0]

        self.pad_top = 12
        self.pad_bottom = 12
        self.pad_left = 14
        self.pad_right = 14
        self.img_size = (40, 100)
        self.padded_size = (64, 128)

        mask_2d = self.valid_mask.copy()
        self.pad_mask = np.pad(mask_2d,
                               ((self.pad_top, self.pad_bottom),
                                (self.pad_left, self.pad_right)),
                               mode='constant', constant_values=False)

        print(f"[SteadySeepageDataset] Mode: {mode}, Samples: {self.n_samples}")
        print(f"  Original size: {self.img_size}, Padded size: {self.padded_size}")
        print(f"  Channel mode: {channel}")
        print(f"  Valid points: {self.valid_mask.sum()} / {self.valid_mask.size}")

    def __len__(self):
        return self.n_samples

    def __getitem__(self, idx):
        ksat = self.ksat[idx].copy()
        pwp = self.pwp[idx].copy()

        if self.channel == 'ksat_only':
            x = np.zeros((1, *self.padded_size), dtype=np.float32)
            x[0, self.pad_top:self.pad_top+40,
                 self.pad_left:self.pad_left+100] = ksat
        elif self.channel == 'pwp_only':
            x = np.zeros((1, *self.padded_size), dtype=np.float32)
            x[0, self.pad_top:self.pad_top+40,
                 self.pad_left:self.pad_left+100] = pwp
        elif self.channel == 'both':
            x = np.zeros((2, *self.padded_size), dtype=np.float32)
            x[0, self.pad_top:self.pad_top+40,
                 self.pad_left:self.pad_left+100] = ksat
            x[1, self.pad_top:self.pad_top+40,
                 self.pad_left:self.pad_left+100] = pwp
        else:
            raise ValueError(f"Unknown channel mode: {self.channel}")

        mask = torch.from_numpy(self.pad_mask).unsqueeze(0).float()

        return torch.from_numpy(x), mask


def get_dataloader(data_path='processed/steady_seepage_data.npz',
                   batch_size=16,
                   channel='ksat_only',
                   num_workers=0):
    train_dataset = SteadySeepageDataset(data_path, mode='train', channel=channel)
    test_dataset = SteadySeepageDataset(data_path, mode='test', channel=channel)

    train_loader = DataLoader(train_dataset, batch_size=batch_size,
                              shuffle=True, num_workers=num_workers)
    test_loader = DataLoader(test_dataset, batch_size=batch_size,
                             shuffle=False, num_workers=num_workers)

    return train_loader, test_loader


if __name__ == '__main__':
    print("="*60)
    print("测试数据加载器")
    print("="*60)

    train_loader, test_loader = get_dataloader(
        data_path='processed/steady_seepage_data.npz',
        batch_size=4,
        channel='ksat_only'
    )

    print("\n测试一个batch:")
    for x, mask in train_loader:
        print(f"  x shape: {x.shape}")  # (B, C, 64, 128)
        print(f"  mask shape: {mask.shape}")  # (B, 1, 64, 128)
        print(f"  x dtype: {x.dtype}")
        print(f"  x range: [{x.min():.4f}, {x.max():.4f}]")
        print(f"  mask sum (valid points): {mask.sum():.0f}")
        break

    print("\n数据加载器测试通过!")
    print("="*60)