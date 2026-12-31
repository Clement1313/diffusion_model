import torch
import torch.nn as nn
import  math

"""
Partie Unet et Encodage de t
-> Utilisation de l'architecture 16x16

-> class Unet:  arhitecture Unet
    -> class TraitementBlock -> pour le block de traitement
    -> class UpSampleBlock -> pour le block upsample

Encodage de t
-> timestep_embedding: passer t en vecteur
"""

def timestep_embedding(t, dim):
    half = dim // 2
    freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / half)
    angles = t.float()[:, None] * freqs
    return torch.cat([torch.sin(angles), torch.cos(angles)], dim=1)

class UpSampleBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)

    def forward(self, x):
        return self.conv(nn.functional.interpolate(x, scale_factor=2, mode="nearest"))

class TraitementBlock(nn.Module):
    def __init__(self, in_channels, out_channels,time_dim):
        super().__init__()
        self.time_proj = nn.Linear(time_dim, out_channels)
        self.norm_in = nn.GroupNorm(8,in_channels)
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.norm_out = nn.GroupNorm(8,out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        if  in_channels != out_channels:
           self.skip = nn.Conv2d(in_channels, out_channels, kernel_size=1)
        else:
            self.skip = None
    def forward(self, x, t):
        res =  self.norm_in(x)
        res = nn.ReLU(inplace=True)(res)
        res = self.conv1(res)
        res = res + self.time_proj(nn.functional.relu(t))[:,:,None,None]
        res = self.norm_out(res)
        res = nn.ReLU(inplace=True)(res)
        res = self.conv2(res)
        if self.skip is not None:
            return res + self.skip(x)
        return res


class Unet(nn.Module):
    def __init__(self,channel=32,t_dim=128,use_time=True):
        super().__init__()
        # initialisation
        self.use_time = use_time
        self.t_dim = t_dim
        self.conv_in = nn.Conv2d(1, channel, kernel_size=3, padding=1)
        self.time_mlp = nn.Sequential(nn.Linear(t_dim, t_dim),nn.ReLU(inplace=True),nn.Linear(t_dim, t_dim))

        # descente
        self.downs = nn.ModuleList([TraitementBlock(channel, channel, t_dim),TraitementBlock(channel,2 * channel,t_dim)])
        self.pools = nn.ModuleList([nn.MaxPool2d(2), nn.MaxPool2d(2)])
        # milieu
        self.middle1 = TraitementBlock(2 * channel, 4 * channel, t_dim)
        self.middle2 = TraitementBlock(4 * channel, 4 * channel, t_dim)
        # remontée
        self.up = nn.ModuleList([UpSampleBlock(4 * channel, 2 * channel),UpSampleBlock(2 * channel,channel)])
        self.up_trait =  nn.ModuleList([TraitementBlock(4 * channel, 2 * channel, t_dim),TraitementBlock(2 * channel,channel, t_dim)])
        #fin
        self.norm_out = nn.GroupNorm(8,channel)
        self.conv_out = nn.Conv2d(channel,1, kernel_size=3, padding=1)
    def forward(self, x_t, t):
        if not self.use_time:
            t = torch.zeros_like(t)
        res = self.conv_in(x_t)
        t_emb = self.time_mlp(timestep_embedding(t, self.t_dim))
        skip = []
        for down, pools in zip(self.downs, self.pools):
            res = down(res, t_emb)
            skip.append(res)
            res = pools(res)
        skip.reverse()
        res = self.middle1(res, t_emb)
        res = self.middle2(res, t_emb)
        for up_trait,up,actual_skip in zip(self.up_trait, self.up,skip):
           res = torch.cat([up(res),actual_skip],dim=1)
           res = up_trait(res, t_emb)
        return self.conv_out(nn.ReLU(inplace=True)(self.norm_out(res)))



