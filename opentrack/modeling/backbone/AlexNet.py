from torch import nn


class AlexNet(nn.Module):

    def __init__(self):
        super().__init__()
        self.stride = 8
        self.conv1 = nn.Sequential(
            nn.Conv2d(3, 96, 11, 2),
            nn.BatchNorm2d(96),
            nn.ReLU()
        )
        self.pool1 = nn.MaxPool2d(3, 2)
        self.conv2 = nn.Sequential(
            nn.Conv2d(96, 256, 5, 1),
            nn.BatchNorm2d(256),
            nn.ReLU()
        )
        self.pool2 = nn.MaxPool2d(3, 2)
        self.conv3 = nn.Sequential(
            nn.Conv2d(256, 192, 3, 1),
            nn.BatchNorm2d(192),
            nn.ReLU()
        )
        self.conv4 = nn.Sequential(
            nn.Conv2d(192, 192, 3, 1),
            nn.BatchNorm2d(192),
            nn.ReLU()
        )
        self.conv5 = nn.Sequential(
            nn.Conv2d(192, 128, 3, 1),
            nn.BatchNorm2d(128),
            nn.ReLU()
        )

    def forward(self, x):
        x = self.conv1(x)
        x = self.pool1(x)
        x = self.conv2(x)
        x = self.pool2(x)
        x = self.conv3(x)
        x = self.conv4(x)
        x = self.conv5(x)
        return x


if __name__ == '__main__':
    import torch
    z = torch.zeros((1, 3, 127, 127))
    x = torch.zeros((1, 3, 255, 255))
    backbone = AlexNet()
    print(backbone(z).shape)
    print(backbone(x).shape)

