import torch
from torchvision.models.swin_transformer import swin_t
from torchvision.models._utils import IntermediateLayerGetter


def multilayer_swin_t(device, weights_path=None):
    model = swin_t()
    model.to(device)
    if weights_path is not None:
        model.load_state_dict(torch.load(weights_path, device))
    model = model.features  # backbone
    multilayer_model = IntermediateLayerGetter(model, {'3': 'layer2', '5': 'layer3', '7': 'layer4'})
    multilayer_model.strides = [8, 16, 32]
    multilayer_model.num_channels = [192, 384, 768]
    return multilayer_model


if __name__ == '__main__':
    backbone = multilayer_swin_t('cuda:0', r'/home/buaad723/桌面/zxp/GraduationProject/code/swin_t-704ceda3.pth')
    x = torch.zeros((4, 3, 512, 640)).to('cuda:0')
    output = backbone(x)
    print([(name, layer.shape) for name, layer in output.items()])



