"""
This code is based on the following paper (journal version):
    Li, B., Xiao, C., Wang, L., Wang, Y., Lin, Z., Li, M., An, W., & Guo, Y. (2023).
    Dense Nested Attention Network for Infrared Small Target Detection.
    IEEE Transactions on Image Processing, 32, 1745–1758.
    DOI: 10.1109/TIP.2022.3199107
Original repository: https://github.com/YeRen123455/Infrared-Small-Target-Detection
"""
import torch
import torch.nn as nn


class ChannelAttention(nn.Module):
    def __init__(self, in_planes, ratio=16):
        super(ChannelAttention, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc1 = nn.Conv2d(in_planes, in_planes // ratio, 1, bias=False)
        self.relu1 = nn.ReLU()
        self.fc2 = nn.Conv2d(in_planes // ratio, in_planes, 1, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = self.fc2(self.relu1(self.fc1(self.avg_pool(x))))
        max_out = self.fc2(self.relu1(self.fc1(self.max_pool(x))))
        out = avg_out + max_out
        return self.sigmoid(out)


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super(SpatialAttention, self).__init__()
        assert kernel_size in (3, 7), 'kernel size must be 3 or 7'
        padding = 3 if kernel_size == 7 else 1
        self.conv1 = nn.Conv2d(2, 1, kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        x = torch.cat([avg_out, max_out], dim=1)
        x = self.conv1(x)
        return self.sigmoid(x)


class VGG_CBAM_Block(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.ca = ChannelAttention(out_channels)
        self.sa = SpatialAttention()

    def forward(self, x):
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        out = self.ca(out) * out
        out = self.sa(out) * out
        out = self.relu(out)
        return out




class Res_CBAM_block(nn.Module):
    def __init__(self, in_channels, out_channels, stride = 1):
        super(Res_CBAM_block, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace = True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(out_channels)
        if stride != 1 or out_channels != in_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride),
                nn.BatchNorm2d(out_channels))
        else:
            self.shortcut = None

        self.ca = ChannelAttention(out_channels)
        self.sa = SpatialAttention()

    def forward(self, x):
        residual = x
        if self.shortcut is not None:
            residual = self.shortcut(x)
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        out = self.ca(out) * out
        out = self.sa(out) * out
        out += residual
        out = self.relu(out)
        return out


class DNANet(nn.Module):
    def __init__(self, input_channels, block=Res_CBAM_block, num_blocks=[2, 2, 2, 2], nb_filter=[16, 32, 64, 128, 256], return_layers=None):
        super(DNANet, self).__init__()
        all_layers = ['layer0', 'layer1', 'layer2', 'layer3', 'layer4']
        if return_layers is None:
            self.return_layers = ['layer0']
        else:
            assert set(return_layers).issubset(all_layers)
            self.return_layers = return_layers
        self.return_layers.sort()
        self.shallowest_layer = int(self.return_layers[0][-1])
        self.num_channels = []
        for return_layer in return_layers:
            self.num_channels.append(nb_filter[all_layers.index(return_layer)])
        self.pool = nn.MaxPool2d(2, 2)
        self.up = nn.Upsample(scale_factor=2,   mode='bilinear', align_corners=True)
        self.down = nn.Upsample(scale_factor=0.5, mode='bilinear', align_corners=True)

        self.up_4 = nn.Upsample(scale_factor=4,   mode='bilinear', align_corners=True)
        self.up_8 = nn.Upsample(scale_factor=8,   mode='bilinear', align_corners=True)
        self.up_16 = nn.Upsample(scale_factor=16,  mode='bilinear', align_corners=True)

        

        if self.shallowest_layer <= 4:
            self.conv0_0 = self._make_layer(block, input_channels, nb_filter[0])
            self.conv1_0 = self._make_layer(block, nb_filter[0],  nb_filter[1], num_blocks[0])
            self.conv2_0 = self._make_layer(block, nb_filter[1],  nb_filter[2], num_blocks[1])
            self.conv3_0 = self._make_layer(block, nb_filter[2],  nb_filter[3], num_blocks[2])
            self.conv4_0 = self._make_layer(block, nb_filter[3],  nb_filter[4], num_blocks[3])

        if self.shallowest_layer <= 3:
            self.conv0_1 = self._make_layer(block, nb_filter[0] + nb_filter[1],  nb_filter[0])
            self.conv1_1 = self._make_layer(block, nb_filter[1] + nb_filter[2] + nb_filter[0],  nb_filter[1], num_blocks[0])
            self.conv2_1 = self._make_layer(block, nb_filter[2] + nb_filter[3] + nb_filter[1],  nb_filter[2], num_blocks[1])
            self.conv3_1 = self._make_layer(block, nb_filter[3] + nb_filter[4] + nb_filter[2],  nb_filter[3], num_blocks[2])

        if self.shallowest_layer <= 2:
            self.conv0_2 = self._make_layer(block, nb_filter[0]*2 + nb_filter[1], nb_filter[0])
            self.conv1_2 = self._make_layer(block, nb_filter[1]*2 + nb_filter[2] + nb_filter[0], nb_filter[1], num_blocks[0])
            self.conv2_2 = self._make_layer(block, nb_filter[2]*2 + nb_filter[3] + nb_filter[1], nb_filter[2], num_blocks[1])

        if self.shallowest_layer <= 1:
            self.conv0_3 = self._make_layer(block, nb_filter[0]*3 + nb_filter[1], nb_filter[0])
            self.conv1_3 = self._make_layer(block, nb_filter[1]*3 + nb_filter[2] + nb_filter[0], nb_filter[1], num_blocks[0])

        if self.shallowest_layer <= 0:
            self.conv0_4 = self._make_layer(block, nb_filter[0]*4 + nb_filter[1], nb_filter[0])

    @staticmethod
    def _make_layer(block, input_channels,  output_channels, num_blocks=1):
        layers = [block(input_channels, output_channels)]
        for i in range(num_blocks-1):
            layers.append(block(output_channels, output_channels))
        return nn.Sequential(*layers)

    def forward(self, x):
        layer_features = {}
        if self.shallowest_layer <= 4:
            x0_0 = self.conv0_0(x)
            x1_0 = self.conv1_0(self.pool(x0_0))
            x2_0 = self.conv2_0(self.pool(x1_0))
            x3_0 = self.conv3_0(self.pool(x2_0))
            x4_0 = self.conv4_0(self.pool(x3_0))
            layer_features['layer4'] = x4_0
        if self.shallowest_layer <= 3:
            x0_1 = self.conv0_1(torch.cat([x0_0, self.up(x1_0)], 1))
            x1_1 = self.conv1_1(torch.cat([x1_0, self.up(x2_0), self.down(x0_1)], 1))
            x2_1 = self.conv2_1(torch.cat([x2_0, self.up(x3_0), self.down(x1_1)], 1))
            x3_1 = self.conv3_1(torch.cat([x3_0, self.up(x4_0), self.down(x2_1)], 1))
            layer_features['layer3'] = x3_1
        if self.shallowest_layer <= 2:
            x0_2 = self.conv0_2(torch.cat([x0_0, x0_1, self.up(x1_1)], 1))
            x1_2 = self.conv1_2(torch.cat([x1_0, x1_1, self.up(x2_1), self.down(x0_2)], 1))
            x2_2 = self.conv2_2(torch.cat([x2_0, x2_1, self.up(x3_1), self.down(x1_2)], 1))
            layer_features['layer2'] = x2_2
        if self.shallowest_layer <= 1:
            x0_3 = self.conv0_3(torch.cat([x0_0, x0_1, x0_2, self.up(x1_2)], 1))
            x1_3 = self.conv1_3(torch.cat([x1_0, x1_1, x1_2, self.up(x2_2), self.down(x0_3)], 1))
            layer_features['layer1'] = x1_3
        if self.shallowest_layer <= 0:
            x0_4 = self.conv0_4(torch.cat([x0_0, x0_1, x0_2, x0_3, self.up(x1_3)], 1))
            layer_features['layer0'] = x0_4
        features = []
        for layer in self.return_layers:
            features.append(layer_features[layer])
        return features


# if __name__ == '__main__':
#     dnanet = DNANet(3, Res_CBAM_block, [2, 2, 2, 2], [16, 32, 64, 128, 256], return_layers=['layer0', 'layer1', 'layer4'])
#     print(dnanet.num_channels)
#     x = torch.zeros([8, 3, 640, 512])
#     features = dnanet(x)
#     print(features[0].shape)
#     print(features[1].shape)
#     print(features[2].shape)

