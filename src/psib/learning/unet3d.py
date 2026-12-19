"""Compact volumetric U-Net with configurable through-plane downsampling."""
import torch
from torch import nn
from torch.nn import functional as F


class Block3D(nn.Sequential):
    def __init__(self, inputs, outputs):
        super().__init__(nn.Conv3d(inputs,outputs,3,padding=1,bias=False),
            nn.GroupNorm(4,outputs),nn.SiLU(),
            nn.Conv3d(outputs,outputs,3,padding=1,bias=False),
            nn.GroupNorm(4,outputs),nn.SiLU())


class UNet3D(nn.Module):
    def __init__(self,width=12,inputs=3,pool_z=(1,2,2)):
        super().__init__()
        if width<4 or width%4 or len(pool_z)!=3 or any(v not in (1,2) for v in pool_z):
            raise ValueError('Width must be a multiple of four; three z pooling factors in {1,2} required')
        self.pool_z=tuple(pool_z)
        self.enc1=Block3D(inputs,width)
        self.enc2=Block3D(width,width*2)
        self.enc3=Block3D(width*2,width*4)
        self.bottom=Block3D(width*4,width*8)
        self.dec3=Block3D(width*12,width*4)
        self.dec2=Block3D(width*6,width*2)
        self.dec1=Block3D(width*3,width)
        self.head=nn.Conv3d(width,1,1)

    def forward(self,x):
        a=self.enc1(x)
        b=self.enc2(F.max_pool3d(a,(self.pool_z[0],2,2)))
        c=self.enc3(F.max_pool3d(b,(self.pool_z[1],2,2)))
        d=self.bottom(F.max_pool3d(c,(self.pool_z[2],2,2)))
        for skip,block in ((c,self.dec3),(b,self.dec2),(a,self.dec1)):
            d=block(torch.cat([F.interpolate(d,size=skip.shape[-3:],mode='trilinear',align_corners=False),skip],1))
        return self.head(d)[:,0]
