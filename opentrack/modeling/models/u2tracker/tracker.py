import os
import numpy as np
import torch
from torchvision.transforms import ToTensor

from .u2tracker import build_model

from opentrack.utils import box_ops
from opentrack.modeling.base_tracker import BaseSOTraker


class Tracker(BaseSOTraker):
    def __init__(self, args, cfg, local_rank, global_rank, logger, tb_writer):
        self.model = build_model(cfg.MODEL, cfg.OPTIMIZATION.CRITERION, 'cuda:%d' % local_rank)
        super().__init__('U2Tracker', args, cfg, local_rank, global_rank, logger, tb_writer, self.model)

    @staticmethod
    def data_preprocess(data, device):
        """
        data: list[z, x, [box_z], targets]
        """
        assert len(data) == 3 or len(data) == 4
        for i in range(len(data)):
            if torch.is_tensor(data[i]):
                data[i] = data[i].to(device)
            elif isinstance(data[i], tuple):
                data[i] = [{k: v.to(device) for k, v in target.items()} for target in data[i]]

        b, _, _, _ = data[1].shape
        data_dict = {'z': data[0], 'x': data[1]}
        if len(data) == 3:
            data_dict['targets'] = data[2]
        elif len(data) == 4:
            data_dict['targets'] = data[3]

            box_z = data[2]
            batch_indices = torch.arange(b, dtype=box_z.dtype, device=box_z.device).unsqueeze(1)
            box_z = torch.concat([batch_indices, box_z], dim=1)
            data_dict['box_z'] = box_z
        return data_dict

    def get_loss(self, output, data):
        losses_dict = self.model.criterion(output, data['targets'])
        weight_dict = self.model.criterion.weight_dict
        losses = sum(losses_dict[k] * weight_dict[k] for k in losses_dict.keys() if k in weight_dict)
        return losses

    @torch.no_grad()
    def init(self, image, box=None):
        track_type = self.cfg.MODEL.TRACK_TYPE
        self.model.eval()
        image = ToTensor()(image).unsqueeze(0).to('cuda')
        target_sizes = torch.as_tensor(image.shape[-2:]).unsqueeze(0).to('cuda')
        if track_type == 'SOT':
            self.model.associator.reset()
            self.last_box = [box_ops.box_ltwh_to_xyxy(torch.from_numpy(box).unsqueeze(0).to('cuda:%d' % self.local_rank).to(torch.float32))]
            ref_features = self.model.backbone(image)
            self.model.neck.ref_feat_pyramid = [feature.permute(0, 3, 1, 2) for _, feature in ref_features.items()]
            self.model.associator._initiate_track(box, None)

        elif track_type == 'MOT':
            self.model.associator.reset()
            ref_features = self.model.backbone(image)
            self.model.neck.ref_feat_pyramid = [feature.permute(0, 3, 1, 2) for _, feature in ref_features.items()]
            data = {'x': image}
            outputs = self.model(data)
            res = self.model.postprocessor(outputs, target_sizes, 40)[0]
            for k, v in res.items():
                res[k] = v.cpu().numpy()
            self.model.associator.update(res)
            if self.model.associator.tracks:
                num_tracks = len(self.model.associator.tracks)
                tracklet = np.zeros((num_tracks, 5), dtype=np.float32)
                for i, track in enumerate(self.model.associator.tracks):
                    tracklet[i, 0] = track.track_id
                    tracklet[i, 1:5] = track.box_ltwh()
                return tracklet
            else:
                return None

        else:
            raise KeyError(f'track type {track_type} is not supported')

    @torch.no_grad()
    def update(self, image):
        track_type = self.cfg.MODEL.TRACK_TYPE
        self.model.eval()
        image = ToTensor()(image).unsqueeze(0).to('cuda')
        target_sizes = torch.as_tensor(image.shape[-2:]).unsqueeze(0).to('cuda')

        if track_type == 'SOT':
            data = {'x': image, 'box_z': self.last_box}
            outputs = self.model(data)
            res = self.model.postprocessor(outputs, target_sizes, 1)[0]
            for k, v in res.items():
                res[k] = v.cpu().numpy()
            self.model.associator.predict()
            self.model.associator.update(res)

            if self.model.associator.tracks:
                assert len(self.model.associator.tracks) == 1, f'have {len(self.model.associator.tracks)} tracks at the same time.'
                visibility_flag = 1
                box = self.model.associator.tracks[0].box_ltwh()
                self.last_box = [box_ops.box_ltwh_to_xyxy(torch.from_numpy(box).unsqueeze(0).to('cuda').to(torch.float32))]
                ref_features = self.model.backbone(image)
                self.model.neck.ref_feat_pyramid = [feature.permute(0, 3, 1, 2) for _, feature in ref_features.items()]
            else:
                # print('no')
                visibility_flag = 0
                box = np.array([0., 0., 0., 0.])

            return visibility_flag, box

        elif track_type == 'MOT':
            data = {'x': image}
            outputs = self.model(data)
            ref_features = self.model.backbone(image)
            self.model.neck.ref_feat_pyramid = [feature.permute(0, 3, 1, 2) for _, feature in ref_features.items()]
            res = self.model.postprocessor(outputs, target_sizes, 40)[0]

            for k, v in res.items():
                res[k] = v.cpu().numpy()
            self.model.associator.predict()
            self.model.associator.update(res)
            if self.model.associator.tracks:
                num_tracks = len(self.model.associator.tracks)
                tracklet = np.zeros((num_tracks, 5), dtype=np.float32)
                for i, track in enumerate(self.model.associator.tracks):
                    tracklet[i, 0] = track.track_id
                    tracklet[i, 1:5] = track.box_ltwh()
                return tracklet
            else:
                return None

        else:
            raise KeyError(f'track type {track_type} is not supported')




