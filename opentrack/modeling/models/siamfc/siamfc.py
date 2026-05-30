import torch
from torch import nn

from opentrack.modeling.backbone import AlexNet
from opentrack.modeling.head import XCorr


class SiamFC(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = AlexNet()
        self.xcorr = XCorr()
        self.stride = self.backbone.stride

    def forward(self, z, x):
        z = self.backbone(z)
        x = self.backbone(x)
        response = self.xcorr(z, x)
        return response


if __name__ == '__main__':
    net = SiamFC()
    print(net)
    z = torch.zeros((16, 3, 127, 127))
    x = torch.zeros((16, 3, 255, 255))
    print(net(z, x).shape)

