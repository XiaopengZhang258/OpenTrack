import os

import cv2
import numpy as np
import torch
from torch import optim
from torch.utils.data import DataLoader

from opentrack.utils.common import load_pretrained_model, crop_and_resize, calculate_sot_accuracy
from opentrack.utils.weight_init import weight_init_relu
from opentrack.datasets import SOTDataset
from opentrack.modeling.loss import BalancedLoss
from opentrack.modeling.base_tracker import BaseSOTraker
from .siamfc import SiamFC


class Tracker(BaseSOTraker):
    def __init__(self, cfg, logger):
        super().__init__('SiamFC', cfg, logger)

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = SiamFC()
        self.model.to(self.device)
        if self.cfg.MODEL.PRETRAINED is not None:
            load_pretrained_model(self.model, self.cfg.MODEL.PRETRAINED, self.device)
        else:
            self.model.apply(weight_init_relu)
        self.loss_fn = BalancedLoss().to(self.device)
        self.datasets = self.build_datasets()
        self.optimizer, self.scheduler = self.build_optimizer_and_scheduler()

    def train(self):
        # train_set = SOTDataset(train_path, 'train', ReferenceCrop(127, 255), pairs_per_seq)
        # train_loader = DataLoader(train_set, 8, shuffle=True)
        optim_cfg = self.cfg.OPTIMIZATION
        train_set = self.datasets.get('train', None)
        assert train_set is not None
        train_loader = DataLoader(train_set, batch_size=optim_cfg.BATCH_SIZE, shuffle=True)
        val_set = self.datasets.get('val', None)

        self.model.train()
        for i in range(optim_cfg.NUM_EPOCHES):
            for it, data in enumerate(train_loader):
                loss = self.train_step(data)
                self.logger.info('Epoch: {} [{}/{}] Loss: {:.5f}'.format(
                    i+1, it + 1, len(train_loader), loss))
                # print('Epoch: {} [{}/{}] Loss: {:.5f}'.format(
                #     i+1, it + 1, len(train_loader), loss))
            self.scheduler.step()

            if (i+1) % optim_cfg.CKPT_SAVE_INTERVAL == 0 and i+1 >= optim_cfg.MIN_CKPT_SAVE_EPOCH:
                save_file = os.path.join(r"D:\GraduationProject\code\ckp", f'epoch_{i+1}.pth')
                torch.save(self.model.state_dict(), save_file)
                print(f'保存至{save_file}')
            if val_set is not None:
                if (i+1) % optim_cfg.EVAL_INTERVAL == 0:
                    acc, fps = self.eval()

    def train_step(self, data):
        z, x = data
        z.to(self.device)
        x.to(self.device)

        response = self.model(z, x)
        if not (hasattr(self, 'label') and self.label.size() == response.size()):
            self._create_label(response.size())
        loss = self.loss_fn(response, self.label)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        return loss.item()

    def _create_label(self, size):
        n, c, h, w = size
        x_distance = np.abs(np.arange(w) - (w-1) / 2)
        y_distance = np.abs(np.arange(h) - (h-1) / 2)
        x_distance, y_distance = np.meshgrid(x_distance, y_distance)
        distance = x_distance + y_distance

        r_pos = 2
        label = np.where(distance <= r_pos, 1, 0).reshape((1, 1, h, w))
        label = np.tile(label, (n, c, 1, 1))
        self.label = torch.from_numpy(label).to(self.device).float()

    @torch.no_grad()
    def eval(self):
        dataset = self.datasets.get('val')
        print(f'len(val):{len(dataset)}')
        print(dataset.subset)
        sot_acc = 0.0
        fps = 0.0
        for i, data in enumerate(dataset):
            img_files, visibility_flags, boxes = data
            predict_vis_flags, predict_boxes, predict_times = self.track(img_files=img_files, box=boxes[0], visualize=False)
            sot_acc += calculate_sot_accuracy(visibility_flags, boxes, predict_vis_flags, predict_boxes)
            fps += predict_times[1:].mean()
            print(f'the {i}th video eval result: acc({sot_acc}, fps({predict_times[1:].mean()})')
        sot_acc = sot_acc / len(dataset)
        fps = fps / len(dataset)
        print(f'eval result: acc({sot_acc}), fps({fps})')
        return sot_acc, fps

    @torch.no_grad()
    def init(self, image, box):
        # set to evaluation mode
        self.model.eval()

        # convert box center based [x, y, w, h]
        box = np.array([
            box[0] + box[2] / 2,
            box[1] + box[3] / 2,
            box[2], box[3]], dtype=np.float32)
        self.target_center, self.target_size = box[:2], box[2:]

        # create hanning window
        self.hann_window = np.outer(
            np.hanning(self.cfg.EVALUATION.RESPONSE_UPSIZE),
            np.hanning(self.cfg.EVALUATION.RESPONSE_UPSIZE))
        self.hann_window /= self.hann_window.sum()

        self.scales = [self.cfg.EVALUATION.SCALE_RATIO ** f
                       for f in self.cfg.EVALUATION.SCALE_FACTORS]

        # exemplar and search sizes
        context = self.cfg.MODEL.CONTEXT * np.sum(self.target_size)
        self.z_sz = np.sqrt(np.prod(self.target_size + context))
        self.x_sz = self.z_sz * \
                    self.cfg.MODEL.INSTANCE_SIZE / self.cfg.MODEL.EXAMPLE_SIZE

        # exemplar image
        z = crop_and_resize(
            image, self.target_center, self.z_sz,
            self.cfg.MODEL.EXAMPLE_SIZE)

        # exemplar features
        z = torch.from_numpy(z).to(
            self.device).permute(2, 0, 1).unsqueeze(0).float()
        self.kernel = self.model.backbone(z)

    @torch.no_grad()
    def update(self, image):
        self.model.eval()

        # search images
        x = [crop_and_resize(
            image, self.target_center, self.x_sz * scale,
            self.cfg.MODEL.INSTANCE_SIZE) for scale in self.scales]
        x = np.stack(x, axis=0)
        x = torch.from_numpy(x).to(
            self.device).permute(0, 3, 1, 2).float()

        # responses
        x = self.model.backbone(x)
        responses = self.model.xcorr(self.kernel, x)
        responses = responses.squeeze(1).cpu().numpy()

        # upsample responses and penalize scale changes
        responses = np.stack([cv2.resize(
            u, (self.cfg.EVALUATION.RESPONSE_UPSIZE, self.cfg.EVALUATION.RESPONSE_UPSIZE),
            interpolation=cv2.INTER_CUBIC)
            for u in responses])
        # responses[:self.cfg.scale_num // 2] *= self.cfg.scale_penalty
        # responses[self.cfg.scale_num // 2 + 1:] *= self.cfg.scale_penalty

        # peak scale
        scale_id = np.argmax(np.amax(responses, axis=(1, 2)))

        # peak location
        response = responses[scale_id]
        response -= response.min()
        response /= response.sum() + 1e-16
        response = ((1 - self.cfg.EVALUATION.WINDOW_INFLUENCE) * response +
                    self.cfg.EVALUATION.WINDOW_INFLUENCE * self.hann_window)
        if response.max() >= 5.0e-5:
            visibility_flag = 1
            loc = np.unravel_index(response.argmax(), response.shape)

            # locate target center
            disp_in_response = np.array(loc) - self.cfg.EVALUATION.RESPONSE_UPSIZE / 2
            disp_in_instance = disp_in_response * self.model.stride / self.cfg.EVALUATION.RESPONSE_UPSIZE * 17
            disp_in_image = disp_in_instance * self.x_sz * self.scales[scale_id] / self.cfg.MODEL.INSTANCE_SIZE
            self.target_center += disp_in_image[::-1]

            # update target size
            scale = (1 - self.cfg.EVALUATION.SCALE_LR) * 1.0 + self.cfg.EVALUATION.SCALE_LR * self.scales[scale_id]
            self.target_size *= scale
            self.z_sz *= scale
            self.x_sz *= scale

            # return left-top based bounding box
            box = np.array([
                self.target_center[0] - self.target_size[0] / 2,
                self.target_center[1] - self.target_size[1] / 2,
                self.target_size[0], self.target_size[1]])
        else:
            visibility_flag = 0
            box = np.array([0., 0., 0., 0.])

        return visibility_flag, box


















