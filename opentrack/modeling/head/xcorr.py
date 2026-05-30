import torch
from torch import nn
import torch.nn.functional as F


class XCorr(nn.Module):
    def __init__(self, scale=0.001):
        super().__init__()
        self.scale = scale

    def forward(self, z, x):
        nx, c, h, w = x.shape  # 由于多尺度跟踪，z和x的第一个维度不一定一致
        nz = z.shape[0]
        x = x.view(-1, nz*c, h, w)
        response = F.conv2d(x, z, groups=nz)
        response = response.view(-1, 1, response.shape[2], response.shape[3])
        response *= self.scale
        return response


if __name__ == '__main__':
    z = torch.ones(1, 1, 6, 6)
    x = torch.zeros(3, 1, 22, 22)
    x[0, 0, 5:11, 5:11] = z
    xcorr = XCorr()
    print(xcorr(z, x).shape)
    print(torch.argmax(xcorr(z, x)))