import os
import sys
import inspect
import shutil
import yaml
import numbers
from typing import List
from easydict import EasyDict
import logging

import cv2
import numpy as np
import random
import copy
import torch
from torch import nn
import torch.nn.functional as F
from torchvision.ops.boxes import box_area


# file operation
def load_pretrained_model(model, path, device, dist_mode=False):
    # TODO: change the function when the checkpoint contain some other information(optimizer, lr_scheduler et.al.)
    if dist_mode:
        model.module.load_state_dict(torch.load(path, device))
    else:
        model.load_state_dict(torch.load(path, device))


def load_config(config_file):
    with open(config_file, 'r') as f:
        cfg = yaml.load(f, Loader=yaml.FullLoader)
    return EasyDict(cfg)


def backup_source_code(backup_dir):
    ignore_hidden = shutil.ignore_patterns(
        ".idea", ".git*", "*pycache*",
        "cfgs", "data", "output")

    if os.path.exists(backup_dir):
        shutil.rmtree(backup_dir)

    shutil.copytree('.', backup_dir, ignore=ignore_hidden)


def get_valid_args(obj, input_args, free_keys=None):
    if free_keys is None:
        free_keys = []
    if inspect.isfunction(obj):
        expected_keys = inspect.getfullargspec(obj)[0]
    elif inspect.isclass(obj):
        expected_keys = inspect.getfullargspec(obj.__init__)[0]
    else:
        raise ValueError('Just support function and class object!')
    unexpected_keys = list()
    expected_args = {}
    for k, v in input_args.items():
        k = k.lower()
        if k in expected_keys:
            expected_args[k] = v
        elif k in free_keys:
            pass
        else:
            unexpected_keys.append(k)
    if unexpected_keys:
        print("Find Unexpected Args(%s) in the Configuration of - %s -" % (', '.join(unexpected_keys), obj.__name__))
    return expected_args


# set environment
def set_random_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# record log
def create_logger(log_file=None, rank=0, log_level=logging.INFO):
    logger = logging.getLogger(__name__)
    logger.setLevel(log_level if rank == 0 else 'ERROR')
    formatter = logging.Formatter('%(asctime)s  %(levelname)5s  %(message)s')
    console = logging.StreamHandler()
    console.setLevel(log_level if rank == 0 else 'ERROR')
    console.setFormatter(formatter)
    logger.addHandler(console)
    if log_file is not None:
        file_handler = logging.FileHandler(filename=log_file)
        file_handler.setLevel(log_level if rank == 0 else 'ERROR')
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    logger.propagate = False
    return logger


def show_info(args, cfg, logger):
    if args is not None:
        logger.info('------------ args ------------')
        for k, v in vars(args).items():
            logger.info('{:16} {}'.format(k, v))
        logger.info('------------ cfgs ------------')
    for k, v in cfg.items():
        if isinstance(v, EasyDict):
            logger.info('------------ {} ------------'.format(k))
            show_info(args=None, cfg=v, logger=logger)
            continue
        logger.info('{:16} {}'.format(k, v))


# image_process
def read_image(image_file):
    image = cv2.imread(image_file, cv2.IMREAD_UNCHANGED)
    if image.shape[2] == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    elif image.shape[2] == 1:
        pass
    else:
        raise NotImplementedError(f'The number of channels of image is {image.shape[2]}!')
    return image


def track_visualization(img_files: List[str], tracklets: np.ndarray, save_path: str, name='video1', mode='iv', fps=25):
    assert tracklets.shape[-1] in [4, 6], 'the second dimension of tracklet must be 4(box) or 6(frame+id+box).'

    colors = [
        (0, 0, 255), (0, 255, 0), (255, 0, 0), (0, 255, 255), (255, 255, 0), (255, 0, 255),
        (0, 165, 255), (147, 20, 255), (0, 215, 255), (128, 0, 128), (30, 144, 255), (144, 238, 144),
        (255, 192, 203), (0, 128, 255), (238, 130, 238), (70, 130, 255), (255, 140, 0), (139, 0, 139)
    ]

    all_img = []
    for i, img_file in enumerate(img_files):
        img = cv2.imread(img_file)

        if tracklets.shape[-1] == 4:
            if not np.all(tracklets[i] == 0):
                lt_point = tracklets[i][:2].astype(int)
                rb_point = lt_point + tracklets[i][2:].astype(int)
                img = cv2.rectangle(img, lt_point, rb_point, color=colors[0], thickness=2)
                img = cv2.putText(img, 'has object', (0, 0), 0, 0.75, (0, 255, 0), 2)
            else:
                img = cv2.putText(img, 'no object', (0, 0), 0, 0.75, (0, 255, 0), 2)

        if tracklets.shape[-1] == 6:
            frame_tracklets = tracklets[tracklets[:, 0] == (i + 1)]
            if frame_tracklets.size != 0:
                for tracklet in frame_tracklets:
                    id = int(tracklet[1])
                    lt_point = tracklet[2:4].astype(int)
                    rb_point = lt_point + tracklet[4:6].astype(int)
                    img = cv2.rectangle(img, lt_point, rb_point, color=colors[id % len(colors)], thickness=2)
                    img = cv2.putText(img, str(id), (lt_point[0], lt_point[1] - 10), 0, 0.75,
                                      color=colors[id % len(colors)], thickness=2)
        all_img.append(img)

    os.makedirs(os.path.join(save_path, name), exist_ok=True)
    if 'v' in mode:
        video_path = os.path.join(save_path, name, f'{name}.mp4')
        height, width = all_img[0].shape[:2]
        fourcc = cv2.VideoWriter.fourcc(*'mp4v')
        video_writer = cv2.VideoWriter(video_path, fourcc, fps, (width, height))
    for f, img in enumerate(all_img):
        if 'i' in mode:
            img_path = os.path.join(save_path, name, '{:0>5d}.jpg'.format(f + 1))
            cv2.imwrite(img_path, img)
        if 'v' in mode:
            video_writer.write(img)

    if 'v' in mode:
        video_writer.release()
            

def crop_and_resize(image, center, size, dsize, border_type='mean', interpolation='linear'):
    """
    args:
        image: np.ndarray [H, W, C]
        center: np.ndarray [X, Y]
        size & dsize: int or nd.ndarray ***[W, H]***
    """
    if not isinstance(size, numbers.Number):
        assert len(size) == 2
        size = np.array(size)
    if isinstance(dsize, numbers.Number):
        dsize = (dsize, dsize)
    lt_corner = np.round(center - size / 2).astype(int)
    rb_corner = np.round(center + size / 2).astype(int)

    pads = np.concatenate((
        -lt_corner, rb_corner - image.shape[1::-1]))
    padding = max(0, int(max(pads)))

    if padding > 0:
        if border_type == 'mean':
            border_color = np.mean(image, axis=(0, 1), dtype=float)
        elif border_type == 'zero':
            border_color = (0.0, 0.0 ,0.0)
        else:
            border_color = np.mean(image, axis=(0, 1), dtype=float)
            print(f'Border type "{border_type}" has not been implemented. Use default type "mean".')
        image = cv2.copyMakeBorder(image, padding, padding, padding, padding,
                                 borderType=cv2.BORDER_CONSTANT, value=border_color)
        lt_corner = lt_corner + padding
        rb_corner = rb_corner + padding

    patch = image[lt_corner[1]:rb_corner[1] + 1, lt_corner[0]:rb_corner[0] + 1]
    interpolation_dict = {
        'nearest': cv2.INTER_NEAREST,
        'linear': cv2.INTER_LINEAR,
        'cubic': cv2.INTER_CUBIC,
        'area': cv2.INTER_AREA
    }
    interpolation = interpolation_dict[interpolation]
    patch = cv2.resize(patch, dsize, interpolation=interpolation)
    return patch


# tensor compute and module build
def inverse_sigmoid(x, eps=1e-5):
    x = x.clamp(min=0, max=1)
    x1 = x.clamp(min=eps)
    x2 = (1 - x).clamp(min=eps)
    return torch.log(x1/x2)


def get_clones(module, n):
    return nn.ModuleList([copy.deepcopy(module) for _ in range(n)])


def get_activation_fn(activation):
    """Return an activation function given a string"""
    if activation == "relu":
        return F.relu
    if activation == "gelu":
        return F.gelu
    if activation == "glu":
        return F.glu
    raise RuntimeError(F"activation should be relu/gelu, not {activation}.")


def freeze_bn(module):
    """Freeze the batch normalization layers."""
    for m in module.modules():
        class_name = m.__class__.__name__
        if class_name.find('BatchNorm') != -1:
            m.eval()
    return module


# metrics
@torch.no_grad()
def accuracy(output, target, topk=(1,)):
    """Computes the precision@k for the specified values of k"""
    if target.numel() == 0:
        return [torch.zeros([], device=output.device)]
    maxk = max(topk)
    batch_size = target.size(0)

    _, pred = output.topk(maxk, 1, True, True)
    pred = pred.t()
    correct = pred.eq(target.view(1, -1).expand_as(pred))

    res = []
    for k in topk:
        correct_k = correct[:k].view(-1).float().sum(0)
        res.append(correct_k.mul_(100.0 / batch_size))
    return res








