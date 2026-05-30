import os
import glob
import json
import random
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset
import torchvision

from . import transforms
from opentrack.utils import box_ops
from opentrack.utils.common import read_image


class BaseVideoDataset(object):
    """
    数据集格式
    """

    def __init__(self, root_dir):
        super().__init__()
        assert os.path.exists(root_dir)

        self.root_dir = root_dir
        list_file = os.path.join(self.root_dir, 'list.txt')
        with open(list_file, 'r') as f:
            self.seq_names = f.read().strip().splitlines()
        self.seq_dirs = [os.path.join(root_dir, seq_name)
                         for seq_name in self.seq_names]
        self.anno_files = [os.path.join(seq_dir, 'gt.txt')
                           for seq_dir in self.seq_dirs]

    def __getitem__(self, index):
        if isinstance(index, str):
            if index not in self.seq_names:
                raise Exception('Sequence {} not found.'.format(index))
            index = self.seq_names.index(index)

        name = self.seq_names[index]
        img_files = sorted(glob.glob(
            os.path.join(self.seq_dirs[index], '*.jpg')))
        anno = np.loadtxt(self.anno_files[index], dtype=np.float64)

        return {'name': name,
                'img_files': img_files,
                'annotations': anno}

    def __len__(self):
        return len(self.seq_names)


class SOTDataset(Dataset):
    def __init__(self, dataset_config, subset='train'):
        super().__init__()
        assert subset in ['train', 'val', 'test']
        self.subset = subset
        self.seqs = BaseVideoDataset(os.path.join(dataset_config.PATH, subset))
        self.pairs_per_seq = dataset_config.PAIRS_PER_SEQ
        self.training_transform = None
        self.evaluating_transform = None
        # TODO add evaluating_transform
        if 'TRANSFORM' in dataset_config:
            if 'TRAINING' in dataset_config.TRANSFORM:
                self.training_transform = get_transforms(dataset_config.TRANSFORM.TRAINING)
        else:
            self.training_transform = None

        self.image_to_tensor = torchvision.transforms.ToTensor()

    def __getitem__(self, index):
        index = index % len(self.seqs)
        name = self.seqs[index]['name']
        img_files = self.seqs[index]['img_files']
        annotations = self.seqs[index]['annotations']
        if self.subset == 'train':
            rand_z, rand_x = self._sample_pair(annotations)

            z = self.image_to_tensor(read_image(img_files[rand_z]))
            x = self.image_to_tensor(read_image(img_files[rand_x]))

            box_z = torch.as_tensor(annotations[rand_z, 2:], dtype=torch.float32)
            box_x = torch.as_tensor(annotations[rand_x, 2:], dtype=torch.float32)

            item = {'z': z, 'x': x, 'box_z': box_z, 'box_x': box_x}
            if self.training_transform is not None:
                item = self.training_transform(item)
            return item
        else:
            # annotations = torch.as_tensor(annotations, dtype=torch.float32)
            return {'name': name, 'img_files': img_files, 'annotations': annotations}

    def __len__(self):
        if self.subset == 'train':
            return len(self.seqs)*self.pairs_per_seq
        else:
            return len(self.seqs)

    @staticmethod
    def _sample_pair(anno):
        indices = anno[:, 0][anno[:, 1] == 1] - 1  # index start with 0
        rand_z = np.random.choice(indices)
        mask = np.flatnonzero((indices >= rand_z) & (indices <= rand_z + 100))
        rand_x = np.random.choice(mask)
        rand_x = indices[rand_x]
        return int(rand_z), int(rand_x)


class MOTDataset(Dataset):
    def __init__(self, dataset_config, subset='train'):
        super().__init__()
        assert subset in ['train', 'val', 'test']
        self.subset = subset
        self.seqs = BaseVideoDataset(os.path.join(dataset_config.PATH, subset))
        self.pairs_per_seq = dataset_config.PAIRS_PER_SEQ
        self.training_transform = None
        self.evaluating_transform = None
        # TODO add evaluating_transform
        if 'TRANSFORM' in dataset_config:
            if 'TRAINING' in dataset_config.TRANSFORM:
                self.training_transform = get_transforms(dataset_config.TRANSFORM.TRAINING)
        else:
            self.training_transform = None

        self.image_to_tensor = torchvision.transforms.ToTensor()

    def __getitem__(self, index):
        index = index % len(self.seqs)
        name = self.seqs[index]['name']
        img_files = self.seqs[index]['img_files']
        annotations = self.seqs[index]['annotations']

        if self.subset == 'train':
            rand_z, rand_x = self._sample_pair(annotations)

            z = self.image_to_tensor(read_image(img_files[rand_z]))
            x = self.image_to_tensor(read_image(img_files[rand_x]))

            objects_z = torch.as_tensor(annotations[annotations[:, 0] == (rand_z + 1)][:, 1:6],
                                        dtype=torch.float32)
            objects_x = torch.as_tensor(annotations[annotations[:, 0] == (rand_x + 1)][:, 1:6],
                                        dtype=torch.float32)

            item = {'z': z, 'x': x, 'objects_z': objects_z, 'objects_x': objects_x}
            if self.training_transform is not None:
                item = self.training_transform(item)
            return item
        else:
            # annotations = torch.as_tensor(annotations, dtype=torch.float32)
            return {'name': name, 'img_files': img_files, 'annotations': annotations}

    def __len__(self):
        if self.subset == 'train':
            return len(self.seqs) * self.pairs_per_seq
        else:
            return len(self.seqs)

    @staticmethod
    def _sample_pair(anno):
        indices = anno[:, 0] - 1
        indices = np.unique(indices)  # equal probability for every frame
        rand_z = np.random.choice(indices)
        mask = np.flatnonzero((indices >= rand_z) & (indices <= rand_z + 100))  # where return tuple
        rand_x = np.random.choice(mask)
        rand_x = indices[rand_x]
        return int(rand_z), int(rand_x)


class CocoTypeSOTDataset(Dataset):
    def __init__(self, root_dir, subset, transforms=None):
        super().__init__()
        self.subset = subset
        self.images_folder = os.path.join(root_dir, subset)
        annotations_file = os.path.join(root_dir, 'annotations', subset+'.json')
        assert os.path.exists(annotations_file)
        self.annotations = json.load(open(annotations_file))
        self.num_objects = self._filter_images() if subset == 'train' else len(self.annotations['images'])

    def __getitem__(self, index):
        if self.subset == 'train':
            index = index * 50 + random.randint(0, 49)
        image_info = self.annotations['images'][index]
        annotation = self.annotations['annotations'][index]
        assert image_info['id'] == annotation['image_id']

        image_file = os.path.join(self.images_folder, image_info['file_name'])
        h, w = image_info['height'], image_info['width']
        image = torchvision.transforms.ToTensor()(read_image(image_file))

        target = {}
        bbox = torch.as_tensor(annotation['bbox']).unsqueeze(0).to(dtype=torch.float32)
        bbox = box_ops.box_ltwh_to_cxcywh(bbox)
        size = torch.as_tensor([w, h, w, h])
        bbox = bbox / size
        labels = torch.as_tensor(annotation['category_id'] - 1).unsqueeze(0)  # label start with 0

        target['labels'] = labels
        target['boxes'] = bbox
        target['orig_size'] = torch.as_tensor([h, w])
        return image, target

    def __len__(self):
        if self.subset == 'train':
            return self.num_objects // 50  # make dataset smaller for training
        return self.num_objects

    def _filter_images(self):
        index = 0
        while len(self.annotations['images']) != len(self.annotations['annotations']):
            if self.annotations['images'][index]['id'] != self.annotations['annotations'][index]['image_id']:
                self.annotations['images'].pop(index)
            else:
                index = index + 1
                if index >= len(self.annotations['images']) or index >=len(self.annotations['annotations']):
                    del self.annotations['images'][index:]
                    break
        return len(self.annotations['annotations'])


def get_transforms(trans_cfg):
    if trans_cfg is None:
        return None
    transform_compose = []
    for cur_cfg in trans_cfg:
        cur_trans = getattr(transforms, cur_cfg.NAME)(config=cur_cfg)
        transform_compose.append(cur_trans)
    return transforms.TransCompose(transform_compose)


# if __name__ == '__main__':
#     dataset = MOTDataset(r'/home/buaad723/桌面/zxp/GraduationProject/data/Anti-UAV_Challenge/MultiUAV')
#     z, x, target = dataset[0]
#     print(len(dataset))
#     print(z.shape)
#     print(x.shape)
#     print(target['boxes'].shape)
#     print(target['labels'].shape)
