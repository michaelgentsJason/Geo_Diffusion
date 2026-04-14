import torch
import torch.nn as nn
import torch.nn.functional as F


def activateELU(is_elu, nchan):
    if is_elu:
        return nn.ELU(inplace=True)
    else:
        return nn.PReLU(nchan)


class ConvBnActivate(nn.Module):
    def __init__(self, in_channels, middle_channels, out_channels):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, middle_channels, stride=1, kernel_size=3, padding=1),
            nn.BatchNorm2d(middle_channels),
            activateELU(False, middle_channels),
            nn.Conv2d(middle_channels, out_channels, stride=1, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            activateELU(False, out_channels),
        )

    def forward(self, x):
        return self.conv(x)


class DownSample(nn.Module):
    def __init__(self, out_channels, emb_dim=256):
        super().__init__()
        self.maxpool_conv = nn.MaxPool2d(kernel_size=2, stride=2)
        self.emb_layer = nn.Sequential(
            nn.SiLU(),
            nn.Linear(emb_dim, out_channels),
        )

    def forward(self, x, t):
        x = self.maxpool_conv(x)
        emb = self.emb_layer(t)
        emb = emb[:, :, None, None].repeat(1, 1, x.shape[-2], x.shape[-1])
        return x + emb


class UpSample(nn.Module):
    def __init__(self, in_channels, out_channels, emb_dim=256):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_channels, out_channels, kernel_size=2, stride=2)
        self.emb_layer = nn.Sequential(
            nn.SiLU(),
            nn.Linear(emb_dim, out_channels),
        )

    def forward(self, x, t):
        x = self.up(x)
        emb = self.emb_layer(t)[:, :, None, None].repeat(1, 1, x.shape[-2], x.shape[-1])
        return x + emb


def CatBlock(x1, x2):
    return torch.cat((x1, x2), 1)


class UNet(nn.Module):
    def __init__(self, in_channels=1, out_classes=1, init_feat_channels=32, time_dim=256, device='cuda'):
        super().__init__()
        self.time_dim = time_dim
        self.device = device

        self.down_sample1 = DownSample(init_feat_channels*2, emb_dim=time_dim)
        self.down_sample2 = DownSample(init_feat_channels*4, emb_dim=time_dim)
        self.down_sample3 = DownSample(init_feat_channels*8, emb_dim=time_dim)
        self.down_sample4 = DownSample(init_feat_channels*16, emb_dim=time_dim)

        self.init_conv = ConvBnActivate(in_channels, init_feat_channels, init_feat_channels*2)
        self.down_conv1 = ConvBnActivate(init_feat_channels*2, init_feat_channels*2, init_feat_channels*4)
        self.down_conv2 = ConvBnActivate(init_feat_channels*4, init_feat_channels*4, init_feat_channels*8)
        self.down_conv3 = ConvBnActivate(init_feat_channels*8, init_feat_channels*8, init_feat_channels*16)
        self.down_conv4 = ConvBnActivate(init_feat_channels*16, init_feat_channels*16, init_feat_channels*32)

        self.up_sample1 = UpSample(init_feat_channels*32, init_feat_channels*32, emb_dim=time_dim)
        self.up_conv1 = ConvBnActivate(init_feat_channels*(32+16), init_feat_channels*16, init_feat_channels*16)

        self.up_sample2 = UpSample(init_feat_channels*16, init_feat_channels*16, emb_dim=time_dim)
        self.up_conv2 = ConvBnActivate(init_feat_channels*(16+8), init_feat_channels*8, init_feat_channels*8)

        self.up_sample3 = UpSample(init_feat_channels*8, init_feat_channels*8, emb_dim=time_dim)
        self.up_conv3 = ConvBnActivate(init_feat_channels*(8+4), init_feat_channels*4, init_feat_channels*4)

        self.up_sample4 = UpSample(init_feat_channels*4, init_feat_channels*4, emb_dim=time_dim)
        self.up_conv4 = ConvBnActivate(init_feat_channels*(4+2), init_feat_channels*2, init_feat_channels*2)

        self.final_conv = nn.Conv2d(init_feat_channels*2, out_classes, kernel_size=1)

    def pos_encoding(self, t, channels):
        inv_freq = 1.0 / (
            10000 ** (torch.arange(0, channels, 2, device=self.device).float() / channels)
        )
        pos_enc_a = torch.sin(t.repeat(1, channels // 2) * inv_freq)
        pos_enc_b = torch.cos(t.repeat(1, channels // 2) * inv_freq)
        pos_enc = torch.cat([pos_enc_a, pos_enc_b], dim=-1)
        return pos_enc

    def forward(self, xt, t):
        t = t.unsqueeze(-1).type(torch.float)
        t = self.pos_encoding(t, self.time_dim)

        layer_init = self.init_conv(xt)

        max_pool1 = self.down_sample1(layer_init, t)
        layer_down2 = self.down_conv1(max_pool1)

        max_pool2 = self.down_sample2(layer_down2, t)
        layer_down3 = self.down_conv2(max_pool2)

        max_pool3 = self.down_sample3(layer_down3, t)
        layer_down4 = self.down_conv3(max_pool3)

        max_pool4 = self.down_sample4(layer_down4, t)
        layer_down5 = self.down_conv4(max_pool4)

        layer_up1 = self.up_sample1(layer_down5, t)
        cat_block1 = CatBlock(layer_down4, layer_up1)
        layer_conv_up1 = self.up_conv1(cat_block1)

        layer_up2 = self.up_sample2(layer_conv_up1, t)
        cat_block2 = CatBlock(layer_down3, layer_up2)
        layer_conv_up2 = self.up_conv2(cat_block2)

        layer_up3 = self.up_sample3(layer_conv_up2, t)
        cat_block3 = CatBlock(layer_down2, layer_up3)
        layer_conv_up3 = self.up_conv3(cat_block3)

        layer_up4 = self.up_sample4(layer_conv_up3, t)
        cat_block4 = CatBlock(layer_init, layer_up4)
        layer_conv_up4 = self.up_conv4(cat_block4)

        final_layer = self.final_conv(layer_conv_up4)

        return final_layer


class UNet_with_Mask(nn.Module):
    def __init__(self, in_channels=1, out_classes=1, init_feat_channels=32, time_dim=256, device='cuda'):
        super().__init__()
        self.unet = UNet(in_channels, out_classes, init_feat_channels, time_dim, device)

    def forward(self, x, t, mask=None):
        out = self.unet(x, t)
        if mask is not None:
            out = out * mask
        return out


def test_unet():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = UNet(in_channels=1, out_classes=1, init_feat_channels=32, device=device)
    model = model.to(device)

    x = torch.randn(4, 1, 64, 128).to(device)
    t = torch.randint(0, 1000, (4,)).to(device)

    with torch.no_grad():
        y = model(x, t)

    print(f"Input: {x.shape}")
    print(f"Output: {y.shape}")
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")
    assert y.shape == x.shape, f"Shape mismatch: {y.shape} vs {x.shape}"
    print("UNet test passed!")


if __name__ == '__main__':
    test_unet()