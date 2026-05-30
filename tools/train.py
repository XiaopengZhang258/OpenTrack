import os
import sys
import time
import numpy as np
import argparse
import torch
from torch.utils.tensorboard import SummaryWriter
import torch.distributed as dist

sys.path.insert(0, './')
from opentrack.utils import common
from opentrack.modeling import build_tracker


def get_parser():
    parser = argparse.ArgumentParser()

    parser.add_argument('--dist_mode', action='store_true', default=False, help='distributed data parallel')

    parser.add_argument('--config_file', default=None, required=True, help='config of the track model')
    parser.add_argument('--save_path', default='./experiments/', help='path to save checkpoints and logs')
    parser.add_argument('--exp_tag', default=time.strftime('%Y%m%d%H%M', time.localtime()), help='the name of this experiment')
    parser.add_argument('--random_seed', default=None, help='the random seed')
    parser.add_argument('--no_valuation', default=False)

    parser.add_argument('--workers', type=int, default=4, help='number of workers for dataloader')
    parser.add_argument('--pin_memory', action='store_true', default=False, help='data loader pin memory')

    parser.add_argument('--visualization', default=False)
    parser.add_argument('--backup_source_code', action='store_true', help='backup the current source code')

    args = parser.parse_args()
    return args


if __name__ == '__main__':
    args = get_parser()
    cfg = common.load_config(args.config_file)

    if args.dist_mode:
        dist.init_process_group()
        local_rank = int(os.environ["LOCAL_RANK"])
        global_rank = int(os.environ["RANK"])
        group_rank = int(os.environ["GROUP_RANK"])
    else:
        local_rank = 0
        global_rank = 0
        group_rank = 0

    torch.cuda.set_device(local_rank)
    if args.random_seed is not None:
        seed = args.random_seed + global_rank
        common.set_random_seed(seed)

    args.run_mode = 'train'
    args.exp_root_path = os.path.join(args.save_path, args.exp_tag)
    args.ckpt_path = os.path.join(args.exp_root_path, 'checkpoints')
    if args.visualization:
        args.visualization_path = os.path.join(args.exp_root_path, 'visualization')

    if local_rank == 0:
        os.makedirs(args.exp_root_path, exist_ok=True)
        os.makedirs(args.ckpt_path, exist_ok=True)
        if args.visualization:
            os.makedirs(args.visualization_path, exist_ok=True)
        os.system('cp %s %s' % (args.config_file, args.exp_root_path))
        if args.backup_source_code:
            common.backup_source_code(os.path.join(args.exp_root_path, 'code'))
    if args.dist_mode:
        dist.barrier()

    logger = common.create_logger(os.path.join(args.exp_root_path, 'train_{}_{}.log'.format(time.strftime('%Y%m%d%H%M', time.localtime()), group_rank)), rank=local_rank)
    tb_writer = SummaryWriter(log_dir=os.path.join(args.exp_root_path, 'tensorboard')) if global_rank == 0 else None
    common.show_info(args, cfg, logger)

    tracker = build_tracker(args, cfg, local_rank, global_rank, logger, tb_writer)
    tracker.train()
