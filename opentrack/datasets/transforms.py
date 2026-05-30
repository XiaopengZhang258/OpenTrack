import cv2
import math
import numpy as np
import torch
from torchvision.transforms import Compose, ToTensor, CenterCrop, ToPILImage

from opentrack.utils import common
from opentrack.utils import box_ops

"""
This document is used to declare the functions that convert the original data to 
the format required for training a specific model and some data augment

SOTDataset format(training):
Dict:   'z': the reference image. Tensor of shape (c, h, w)
        'x': the search image. Tensor of shape (c, h, w)
        'box_z': the bounding box of the object in z. Tensor of shape (4,) -> [x, y, w, h]
        'box_x': the bounding box of the object in x. Tensor of shape (4,) -> [x, y, w, h]
        
MOTDataset format(training):
Dict:   'z': the reference image. Tensor of shape (c, h, w)
        'x': the search image. Tensor of shape (c, h, w)
        'objects_z': the id and bounding box of objects in z. Tensor of shape (n, 5) -> [[id, x, y, w, h], ...]
        'objects_x': the id and bounding box of objects in x. Tensor of shape (n, 5) -> [[id, x, y, w, h], ...]
"""


class TransCompose:
    def __init__(self, transforms):
        self.transforms = transforms

    def __call__(self, item):
        for t in self.transforms:
            item = t(item)
        return item


class TransToDetect:
    def __init__(self, config):
        self.original_data_type = config.TYPE

    def __call__(self, item):
        if self.original_data_type == 'SOT':
            x = item['x']
            box_x = item['box_x']

            c, h, w = x.shape
            box_x = box_x / torch.as_tensor([w, h, w, h])

            target = {
                'boxes': box_ops.box_ltwh_to_cxcywh(box_x).unsqueeze(0),
                'labels': torch.zeros((1,), dtype=torch.int64),
                'orig_size': torch.as_tensor([h, w])
            }

            item['target'] = target

            return item['z'], item['x'], item['box_z'], item['target']
        elif self.original_data_type == 'MOT':
            x = item['x']
            box_x = item['objects_x'][:, 1:5]
            num_target = box_x.shape[0]

            c, h, w = x.shape
            box_x = box_x / torch.as_tensor([w, h, w, h])

            target = {
                'boxes': box_ops.box_ltwh_to_cxcywh(box_x),
                'labels': torch.zeros((num_target,), dtype=torch.int64),
                'orig_size': torch.as_tensor([h, w])
            }

            item['target'] = target

            return item['z'], item['x'], item['target']


class ReferenceCrop:
    def __init__(self, config):
        self.example_zs = config.EXAMPLE_SIZE
        self.instance_zs = config.INSTANCE_SIZE
        self.context = config.CONTEXT

        self.transform_z = Compose([
            ToTensor(),
            CenterCrop((self.example_zs, self.example_zs))
        ])

        self.transform_x = ToTensor()

    def __call__(self, item):
        z, x, box_z, box_x = item
        z = self._crop_resize(z, box_z)
        x = self._crop_resize(x, box_x)

        z = self.transform_z(z)
        x = self.transform_x(x)

        return (z, x)

    def _crop_resize(self, img, box: np.ndarray):
        x, y, w, h = box
        center = box[:2] + box[2:]/2
        p = (w+h)/2 * self.context
        crop_size = math.sqrt((w+2*p)*(h+2*p))
        crop_size *= self.instance_zs / self.example_zs
        patch = common.crop_and_resize(img, center, crop_size, self.instance_zs)

        return patch

    def __repr__(self):
        return 'The transform for SiamFC, SiamRPN el at.'


class TempTrans_0419:
    def __init__(self, config):
        self.trans_image = ToTensor()


    def __call__(self, item):
        z, x, box_z, box_x = item
        z = self.trans_image(z)
        x = self.trans_image(x)

        box_z = torch.as_tensor(box_z).unsqueeze(0).to(dtype=torch.float32)
        box_x = torch.as_tensor(box_x).unsqueeze(0).to(dtype=torch.float32)

        box_z = box_ops.box_ltwh_to_xyxy(box_z)
        box_x = box_ops.box_ltwh_to_cxcywh(box_x)

        size = torch.as_tensor([640, 512, 640, 512])
        box_x = box_x / size

        target = {
            'boxes': box_x,
            'labels': torch.zeros((1,), dtype=torch.int64),  # Target IDs
            'orig_size': torch.as_tensor([512, 640])  # Original image size (H, W)
        } 
        

        return z, x, box_z, target
        





