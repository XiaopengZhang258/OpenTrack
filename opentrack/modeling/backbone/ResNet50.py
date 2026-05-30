import torch
import torch.nn as nn


class Bottleneck(nn.Module):
    """
    __init__
        in_channel：残差块输入通道数
        out_channel：残差块输出通道数
        stride：卷积步长
        downsample：在_make_layer函数中赋值，用于控制shortcut图片下采样 H/2 W/2
    """
    expansion = 4   # 残差块第3个卷积层的通道膨胀倍率
    def __init__(self, in_channel, out_channel, stride=1, downsample=None):
        super(Bottleneck, self).__init__()

        self.conv1 = nn.Conv2d(in_channels=in_channel, out_channels=out_channel, kernel_size=1, stride=1, bias=False)   # H,W不变。C: in_channel -> out_channel
        self.bn1 = nn.BatchNorm2d(num_features=out_channel)
        self.conv2 = nn.Conv2d(in_channels=out_channel, out_channels=out_channel, kernel_size=3, stride=stride, bias=False, padding=1)  # H/2，W/2。C不变
        self.bn2 = nn.BatchNorm2d(num_features=out_channel)
        self.conv3 = nn.Conv2d(in_channels=out_channel, out_channels=out_channel*self.expansion, kernel_size=1, stride=1, bias=False)   # H,W不变。C: out_channel -> 4*out_channel
        self.bn3 = nn.BatchNorm2d(num_features=out_channel*self.expansion)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample

    def forward(self, x):
        identity = x    # 将原始输入暂存为shortcut的输出
        if self.downsample is not None:
            identity = self.downsample(x)   # 如果需要下采样，那么shortcut后:H/2，W/2。C: out_channel -> 4*out_channel(见ResNet中的downsample实现)

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)

        out = self.conv3(out)
        out = self.bn3(out)

        out += identity     # 残差连接
        out = self.relu(out)

        return out
    
# 基于PyTorch实现ResNet-18模型
import torch
import torch.nn as nn

# 定义BasicBlock类，实现ResNet-18的残差结构
class BasicBlock(nn.Module):
    def __init__(self, in_channel, out_channel, stride, downsample):
        """
        参数说明：
        in_channel: 输入特征图的通道数
        out_channel: 输出特征图的通道数
        stride: 卷积步长（控制空间分辨率变化）
        downsample: 是否需要下采样（用于调整输入与输出维度差异）
        """
        # 调用父类nn.Module的构造函数
        super(BasicBlock, self).__init__()
        
        # 第一个卷积层（3x3卷积核）
        self.conv1 = nn.Conv2d(
            in_channels=in_channel, 
            out_channels=out_channel, 
            kernel_size=3, 
            stride=stride,  # 控制空间分辨率变化
            padding=1,      # 保持特征图尺寸不变（当stride=1时）
            bias=False      # 卷积层不使用偏置，因为BN会处理偏移
        )
        
        # 批归一化层（加速训练并稳定模型）
        self.bn1 = nn.BatchNorm2d(out_channel)
        
        # 激活函数（ReLU非线性变换）
        self.relu = nn.ReLU()
        
        # 第二个卷积层（3x3卷积核）
        self.conv2 = nn.Conv2d(
            in_channels=out_channel, 
            out_channels=out_channel, 
            kernel_size=3, 
            stride=1,     # 固定步长为1
            padding=1,    # 保持特征图尺寸
            bias=False
        )
        
        # 第二个批归一化层
        self.bn2 = nn.BatchNorm2d(out_channel)
        
        # 下采样模块（当输入与输出维度不匹配时使用）
        self.downsample = downsample

    def forward(self, x):
        # 如果下采样操作不为空，则需要对输入进行下采样得到捷径分支的输出
        if self.downsample is not None:
            residual = self.downsample(x)
        else:  # 保存输入数据，便于后面进行残差链接
            residual = x
        
        # 前向传播主路径
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        
        out = self.conv2(out)
        out = self.bn2(out)
        
        # 残差连接核心：将主路径输出与调整后的输入相加
        out += residual  # 这里原代码有误，应该是residual而不是identity
        out = self.relu(out)  # 非线性激活在残差相加后执行
        
        return out

# 定义完整的ResNet-18网络结构
class ResNet18(nn.Module):
    def __init__(self, return_layers=['layer2', 'layer3', 'layer4']):
        """
        参数：
        num_classes: 分类任务的类别数量
        """
        # 调用父类nn.Module的构造函数
        super(ResNet18, self).__init__()

        self.return_layers = return_layers
        self.return_layers.sort()

        self.num_channels = [128, 256, 512]
        
        # 第一个卷积层（输入通道数设为4可能需要根据实际输入调整）
        self.conv1 = nn.Conv2d(
            in_channels=3,      # 输入通道数为3（需根据实际输入维度修改）
            out_channels=64,    # 输出通道数
            kernel_size=7,      # 大卷积核用于特征提取
            stride=2,           # 初始空间分辨率减半
            padding=3,          # 保持尺寸计算：(7-1)/2=3
            bias=False
        )
        
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU()
        self.maxpool = nn.MaxPool2d(  # 初始最大池化进一步减半空间尺寸
            kernel_size=3, 
            stride=2, 
            padding=1
        )
        
        # 创建四个残差层，分别对应resnet18的四个stage
        # 第一个残差层，输出通道数64，残差块个数2，不进行下采样
        self.layer1 = nn.Sequential(
            BasicBlock(64, 64, 1, None),  # 原代码basic_block应该为BasicBlock
            BasicBlock(64, 64, 1, None)
        )
        # 第二个残差层，输出通道数128，残差块个数2，步长为2，进行下采样
        self.layer2 = nn.Sequential(
            BasicBlock(
                64, 128, 2,
                # 下采样模块：1x1卷积调整通道并下采样
                downsample=nn.Sequential(
                    nn.Conv2d(in_channels=64, out_channels=128, kernel_size=1, stride=2, bias=False),
                    nn.BatchNorm2d(128)
                )
            ),
            BasicBlock(128, 128, 1, None)
        )
        # 第三个残差层，输出通道数256，残差块个数2，步长为2，进行下采样
        self.layer3 = nn.Sequential(
            BasicBlock(
                128, 256, 2,
                downsample=nn.Sequential(
                    nn.Conv2d(in_channels=128, out_channels=256, kernel_size=1, stride=2, bias=False),
                    nn.BatchNorm2d(256)
                )
            ),
            BasicBlock(256, 256, 1, None)
        )
        # 第四个残差层，输出通道数512，残差块个数2，步长为2，进行下采样
        self.layer4 = nn.Sequential(
            BasicBlock(
                256, 512, 2,
                downsample=nn.Sequential(
                    nn.Conv2d(in_channels=256, out_channels=512, kernel_size=1, stride=2, bias=False),
                    nn.BatchNorm2d(512)
                )
            ),
            BasicBlock(512, 512, 1, None)
        )
        
        # 参数初始化
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                # 使用He初始化（Kaiming初始化）
                nn.init.kaiming_normal_(
                    m.weight, 
                    mode='fan_out', 
                    nonlinearity='relu'
                )

    def forward(self, x):
        # 初始卷积处理
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        
        # 通过四个残差层
        layer_features = {}
        x = self.layer1(x)
        x = self.layer2(x)
        layer_features['layer2'] = x
        x = self.layer3(x)
        layer_features['layer3'] = x
        x = self.layer4(x)
        layer_features['layer4'] = x

        features = []
        for layer in self.return_layers:
            features.append(layer_features[layer])
        return features



class ResNet(nn.Module):
    """
    __init__
        block: 堆叠的基本模块
        block_num: 基本模块堆叠个数,是一个list,对于resnet50=[3,4,6,3]
        num_classes: 全连接之后的分类特征维度
        
    _make_layer
        block: 堆叠的基本模块
        channel: 每个stage中堆叠模块的第一个卷积的卷积核个数，对resnet50分别是:64,128,256,512
        block_num: 当期stage堆叠block个数
        stride: 默认卷积步长
    """
    def __init__(self, block_num, block=Bottleneck, return_layers=['layer2', 'layer3', 'layer4']):
        super(ResNet, self).__init__()

        self.return_layers = return_layers
        self.return_layers.sort()

        self.num_channels = [512, 1024, 2048]

        self.in_channel = 64    # conv1的输出维度

        self.conv1 = nn.Conv2d(in_channels=3, out_channels=self.in_channel, kernel_size=7, stride=2, padding=3, bias=False)     # H/2,W/2。C:3->64
        self.bn1 = nn.BatchNorm2d(self.in_channel)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)     # H/2,W/2。C不变
        self.layer1 = self._make_layer(block=block, channel=64, block_num=block_num[0], stride=1)   # H,W不变。downsample控制的shortcut，out_channel=64x4=256
        self.layer2 = self._make_layer(block=block, channel=128, block_num=block_num[1], stride=2)  # H/2, W/2。downsample控制的shortcut，out_channel=128x4=512
        self.layer3 = self._make_layer(block=block, channel=256, block_num=block_num[2], stride=2)  # H/2, W/2。downsample控制的shortcut，out_channel=256x4=1024
        self.layer4 = self._make_layer(block=block, channel=512, block_num=block_num[3], stride=2)  # H/2, W/2。downsample控制的shortcut，out_channel=512x4=2048
        
        for m in self.modules():    # 权重初始化
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')

    def _make_layer(self, block, channel, block_num, stride=1):
        downsample = None   # 用于控制shorcut路的
        if stride != 1 or self.in_channel != channel*block.expansion:   # 对resnet50：conv2中特征图尺寸H,W不需要下采样/2，但是通道数x4，因此shortcut通道数也需要x4。对其余conv3,4,5，既要特征图尺寸H,W/2，又要shortcut维度x4
            downsample = nn.Sequential(
                nn.Conv2d(in_channels=self.in_channel, out_channels=channel*block.expansion, kernel_size=1, stride=stride, bias=False), # out_channels决定输出通道数x4，stride决定特征图尺寸H,W/2
                nn.BatchNorm2d(num_features=channel*block.expansion))
            
        layers = []  # 每一个convi_x的结构保存在一个layers列表中，i={2,3,4,5}
        layers.append(block(in_channel=self.in_channel, out_channel=channel, downsample=downsample, stride=stride)) # 定义convi_x中的第一个残差块，只有第一个需要设置downsample和stride
        self.in_channel = channel*block.expansion   # 在下一次调用_make_layer函数的时候，self.in_channel已经x4

        for _ in range(1, block_num):  # 通过循环堆叠其余残差块(堆叠了剩余的block_num-1个)
            layers.append(block(in_channel=self.in_channel, out_channel=channel))

        return nn.Sequential(*layers)   # '*'的作用是将list转换为非关键字参数传入
    
    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        layer_features = {}
        x = self.layer1(x)
        x = self.layer2(x)
        layer_features['layer2'] = x
        x = self.layer3(x)
        layer_features['layer3'] = x
        x = self.layer4(x)
        layer_features['layer4'] = x

        features = []
        for layer in self.return_layers:
            features.append(layer_features[layer])
        return features
    
# if __name__ == '__main__':
#     ResNet50 = ResNet([3, 4, 6, 3])
#     x = torch.zeros([8, 3, 512, 640])
#     output = ResNet50(x)
#     print(output[0].shape)
#     print(output[1].shape)
#     print(output[2].shape)
