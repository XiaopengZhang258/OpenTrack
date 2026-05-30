import torch
from torch.utils.data import DataLoader, RandomSampler, SequentialSampler
from torch.utils.data.distributed import DistributedSampler

from .base_dataset import SOTDataset, MOTDataset, CocoTypeSOTDataset
from . import transforms


__all__ = {
    'SOT': SOTDataset,
    'MOT': MOTDataset,
    'CocoTypeSOT': CocoTypeSOTDataset,
}


def build_datasets_from_cfg(datasets_cfg, subset):
    dataset_cls = __all__[datasets_cfg.TYPE]
    dataset = dataset_cls(datasets_cfg, subset)
    return dataset


def build_dataloader(dataset, batch_size, is_dist, workers, pin_memory):

    shuffle = True
    if is_dist:
        sampler = DistributedSampler(dataset, shuffle=shuffle)
    else:
        sampler = RandomSampler(dataset) if shuffle else SequentialSampler(dataset)

    loader = DataLoader(
        dataset=dataset,
        batch_size=batch_size,
        sampler=sampler,
        num_workers=workers,
        collate_fn=image_target_collate,
        pin_memory=pin_memory,
        drop_last=False
    )
    return loader


def image_target_collate(batch):
    batch = list(zip(*batch))
    for i in range(len(batch)):
        if all(torch.is_tensor(item) for item in batch[i]):
            batch[i] = torch.stack(batch[i], dim=0)
    return batch

    
