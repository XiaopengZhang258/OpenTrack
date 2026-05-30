import torch
import torch.nn as nn
import torch.distributed as dist
import torch.optim
import numpy as np
import os
import time
import tqdm

from opentrack.utils import common
from opentrack.utils import metrics
from opentrack.datasets import build_datasets_from_cfg, build_dataloader


class BaseSOTraker:

    def __init__(self, name, args, cfg, local_rank, global_rank, logger, tb_writer, model):
        self.name = name
        self.args = args
        self.cfg = cfg
        self.local_rank = local_rank
        self.global_rank = global_rank
        self.logger = logger
        self.tb_writer = tb_writer

        self.model = self.build_model(model)

        if self.args.run_mode == 'train':
            self.train_dataset = self.build_datasets('train')
            if not args.no_valuation:
                self.val_dataset = self.build_datasets('val')
            self.optimizer, self.scheduler = self.build_optimizer_and_scheduler()
            self.scaler = torch.amp.GradScaler(enabled=cfg.OPTIMIZATION.AMP)
        if self.args.run_mode == 'test':
            self.test_dataset = self.build_datasets('test')

    def init(self, image, box):
        raise NotImplementedError()

    def update(self, image):
        raise NotImplementedError()

    @staticmethod
    def data_preprocess(data, device):
        raise NotImplementedError()

    def get_loss(self, output, data):
        raise NotImplementedError()

    def track(self, data):
        track_type = self.cfg.MODEL.TRACK_TYPE
        if track_type == 'SOT':
            img_files, annotations = data['img_files'], data['annotations']

            frame_num = len(img_files)
            visibility_flags = np.zeros(frame_num)
            boxes = np.zeros((frame_num, 4))
            boxes[0] = annotations[0, -4:]
            visibility_flags[0] = 1
            times = np.zeros(frame_num)

            for f, img_file in enumerate(img_files):
                image = common.read_image(img_file)
                start_time = time.time()
                if f == 0:
                    self.init(image, boxes[0])
                else:
                    visibility_flags[f], boxes[f, :] = self.update(image)
                times[f] = time.time() - start_time
            if self.args.visualization:
                common.track_visualization(img_files,  boxes, self.args.visualization_path, name=data['name'])
            return {'visibility': visibility_flags, 'boxes': boxes, 'times': times}

        elif track_type == 'MOT':
            img_files= data['img_files']

            frame_num = len(img_files)
            times = np.zeros(frame_num)
            for f, img_file in enumerate(img_files):
                image = common.read_image(img_file)
                start_time = time.time()
                if f == 0:
                    tracklet = self.init(image, None)
                    if tracklet is not None:
                        num_track = tracklet.shape[0]
                        frame_id = np.full(num_track, f+1, dtype=np.float32)
                        tracklet = np.concatenate([frame_id[:, None], tracklet], axis=1)
                else:
                    new_tracklet = self.update(image)
                    if new_tracklet is not None:
                        num_track = new_tracklet.shape[0]
                        frame_id = np.full(num_track, f+1, dtype=np.float32)
                        new_tracklet = np.concatenate([frame_id[:, None], new_tracklet], axis=1)
                    if tracklet is None:
                        tracklet = new_tracklet
                    elif new_tracklet is None:
                        pass
                    else:
                        tracklet = np.concatenate([tracklet, new_tracklet], axis=0)

                times[f] = time.time() - start_time
            
            if self.args.visualization:
                common.track_visualization(img_files, tracklet, self.args.visualization_path, name=data['name'])

            return {'tracklet': tracklet, 'times': times}

    def build_model(self, model):

        if self.cfg.OPTIMIZATION.get('SYNC_BN', False) and self.args.dist_mode:
            model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)
            self.logger.info('Convert batch norm to sync batch norm')
        model = model.to(self.local_rank)

        if self.args.dist_mode:
            model = nn.parallel.DistributedDataParallel(model, device_ids=[self.local_rank])

        if self.cfg.MODEL.PRETRAINED:
            self.logger.info('Loading parameters from checkpoint %s' % self.cfg.MODEL.PRETRAINED)
            if not os.path.isfile(self.cfg.MODEL.PRETRAINED):
                raise FileNotFoundError
            common.load_pretrained_model(
                model, self.cfg.MODEL.PRETRAINED, device='cuda:%d' % self.local_rank,
                dist_mode=self.args.dist_mode)
        return model

    def build_datasets(self, subset):
        cfg = self.cfg.DATASETS
        dataset = build_datasets_from_cfg(cfg, subset)
        return dataset

    def build_optimizer_and_scheduler(self):
        optimization_cfg = self.cfg.OPTIMIZATION

        optimizer_cls = getattr(torch.optim, optimization_cfg.OPTIMIZER.NAME)
        valid_args = common.get_valid_args(optimizer_cls, optimization_cfg.OPTIMIZER, ['name'])
        optimizer = optimizer_cls(params=[p for p in self.model.parameters() if p.requires_grad], **valid_args)

        scheduler_cls = getattr(torch.optim.lr_scheduler, optimization_cfg.SCHEDULER.NAME)
        valid_args = common.get_valid_args(scheduler_cls, optimization_cfg.SCHEDULER, ['name'])
        scheduler = scheduler_cls(optimizer, **valid_args)
        return optimizer, scheduler

    def train(self, last_epoch=0):
        # need to implement 'data_preprocess' and 'get_loss' method in your model

        train_loader = build_dataloader(self.train_dataset,
                                        self.cfg.OPTIMIZATION.BATCH_SIZE_PER_GPU,
                                        self.args.dist_mode,
                                        self.args.workers,
                                        self.args.pin_memory)

        self.model.train()
        if self.cfg.OPTIMIZATION.get('FREEZE_BN', False):
            self.model = common.freeze_bn(self.model)

        total_epochs = self.cfg.OPTIMIZATION.NUM_EPOCHS
        tbar = tqdm.trange(last_epoch+1,
                           total_epochs+1,
                           desc='Epoch',
                           unit='epoch',
                           dynamic_ncols=True,
                           disable=(self.local_rank != 0))

        # data_preprocess = self.model.module.data_preprocess if self.args.dist_mode else self.model.data_preprocess
        # loss_func = self.model.module.get_loss if self.args.dist_mode else self.model.get_loss

        for epoch in tbar:
            if self.args.dist_mode:
                train_loader.sampler.set_epoch(epoch-1)  # Attention: the sampler start with 0

            for it, data in enumerate(train_loader):
                self.optimizer.zero_grad()
                lr = self.optimizer.param_groups[0]['lr']

                data = self.data_preprocess(data, device='cuda:%d' % self.local_rank)

                with torch.amp.autocast(device_type='cuda', enabled=self.cfg.OPTIMIZATION.AMP):
                    output = self.model(data)
                    loss = self.get_loss(output, data)

                self.scaler.scale(loss.cuda()).backward()
                self.scaler.unscale_(self.optimizer)

                # TODO add the grad_clip function here

                self.scaler.step(self.optimizer)
                self.scaler.update()

                if it % 50 == 0 and it >= 50:
                    message = ('Training Epoch:{:>2d}/{} Iter:{:>4d}/{} '
                                'Loss:{:#.6g} LR:{:.4e} '
                                ).format(epoch, total_epochs, it, len(train_loader),
                                        loss.item(), lr)
                    self.logger.info(message)
            
            self.scheduler.step()

            if self.args.dist_mode:
                dist.barrier()
            
            if epoch % self.cfg.OPTIMIZATION.CKPT_SAVE_INTERVAL == 0 and epoch >= self.cfg.OPTIMIZATION.MIN_CKPT_SAVE_EPOCH:
                ckpt_path = os.path.join(self.args.ckpt_path, f'epoch_{epoch}.pth')
                torch.save(self.model.state_dict(), ckpt_path)
                print(f'保存至{ckpt_path}')

    def evaluate(self):
        track_type = self.cfg.MODEL.TRACK_TYPE

        if self.args.run_mode == 'train':
            dataset = self.val_dataset
        elif self.args.run_mode == 'test':
            dataset = self.test_dataset
        else:
            raise Exception(f'unknown run_mode {self.args.run_mode}')

        self.model.eval()
        all_results = {}
        num_videos = len(dataset)
        for i in range(num_videos):
            data = dataset[i]
            print(f'>>>>> video {data["name"]} is being evaluating <<<<<')
            predict = self.track(data)
            if track_type == 'SOT':
                results = metrics.compute_sot_ope(predict['boxes'], data['annotations'])
                results['state_accuracy'] = metrics.compute_state_accuracy(
                    data['annotations'], predict['visibility'], predict['boxes']
                )
                message = 'Success: {:>.2f}%   Prcn: {:>.2f}%  Norm_Prcn: {:>.2f}%   SA: {:>.2f}'.format(
                    results['success'], results['precision'], results['norm_precision'], results['state_accuracy']
                )
                self.logger.info('\n'+data['name']+'\n'+message)
                
            elif track_type == 'MOT':
                results, message = metrics.compute_clear_mot(predict['tracklet'], data['annotations'])
                self.logger.info('\n'+data['name']+'\n'+message)
            else:
                raise KeyError(f'track type {track_type} is not supported.')

            for key, value in results.items():
                if key not in all_results:
                    all_results[key] = value
                else:
                    all_results[key] += value

        all_results = {key: value / num_videos for key, value in all_results.items()}
        self.logger.info('------------ Overall Metrics ------------')
        self.logger.info(all_results)


