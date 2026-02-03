
# --------------------------------------------------------
# InternImage
# Copyright (c) 2022 OpenGVLab
# Licensed under The MIT License [see LICENSE for details]
# --------------------------------------------------------

import os

import numpy as np
import torch
import torch.distributed as dist
from timm.data import Mixup, create_transform
from torchvision import transforms

from .cached_image_folder import (CachedImageFolder, ImageCephDataset,
                                  INat18ImageCephDataset,
                                  INat18ParserCephImage)
from .samplers import NodeDistributedSampler, SubsetRandomSampler
from .mimic_dataset import build_mimic_dataset

try:
    from torchvision.transforms import InterpolationMode

    def _pil_interp(method):
        if method == 'bicubic':
            return InterpolationMode.BICUBIC
        elif method == 'lanczos':
            return InterpolationMode.LANCZOS
        elif method == 'hamming':
            return InterpolationMode.HAMMING
        else:
            return InterpolationMode.BILINEAR
except:
    from timm.data.transforms import _pil_interp


class TTA(torch.nn.Module):

    def __init__(self, size, scales=[1.0, 1.05, 1.1]):
        super().__init__()
        self.size = size
        self.scales = scales

    def forward(self, img):
        out = []
        cc = transforms.CenterCrop(self.size)
        for scale in self.scales:
            size_ = int(scale * self.size)
            rs = transforms.Resize(size_, interpolation=_pil_interp('bicubic'))
            img_ = rs(img)
            img_ = cc(img_)
            out.append(img_)

        return out

    def __repr__(self) -> str:
        return f'{self.__class__.__name__}(size={self.size}, scale={self.scales})'


def build_loader(config):
    if config.DATA.DATASET == 'imagenet':
        dataset_train, dataset_val = build_dataset(config)
    elif config.DATA.DATASET == 'mimic':
        dataset_train = build_mimic_dataset(config, is_train=True)
        dataset_val = build_mimic_dataset(config, is_train=False)
        
        # For MIMIC, we know it's 14 classes
        config.defrost()
        config.MODEL.NUM_CLASSES = 14
        config.freeze()
    else:
        raise NotImplementedError(f"Unknown dataset: {config.DATA.DATASET}")

    config.defrost()
    config.MODEL.NUM_CLASSES = dataset_train.num_classes
    config.freeze()
    
    dataset_test = None  # No separate test set for now
    
    print(f"local rank {config.LOCAL_RANK} / global rank {dist.get_rank()} successfully build train dataset")
    print(f"local rank {config.LOCAL_RANK} / global rank {dist.get_rank()} successfully build val dataset")
    
    num_tasks = dist.get_world_size()
    global_rank = dist.get_rank()
    
    sampler_train = torch.utils.data.DistributedSampler(
        dataset_train, num_replicas=num_tasks, rank=global_rank, shuffle=True
    )
    
    sampler_val = torch.utils.data.DistributedSampler(
        dataset_val, num_replicas=num_tasks, rank=global_rank, shuffle=False
    )
    
    data_loader_train = torch.utils.data.DataLoader(
        dataset_train, sampler=sampler_train,
        batch_size=config.DATA.BATCH_SIZE,
        num_workers=config.DATA.NUM_WORKERS,
        pin_memory=config.DATA.PIN_MEMORY,
        drop_last=True,
        persistent_workers=True if config.DATA.NUM_WORKERS > 0 else False,
        prefetch_factor=4 if config.DATA.NUM_WORKERS > 0 else 2,
    )

    data_loader_val = torch.utils.data.DataLoader(
        dataset_val, sampler=sampler_val,
        batch_size=config.DATA.BATCH_SIZE,
        shuffle=False,
        num_workers=config.DATA.NUM_WORKERS,
        pin_memory=config.DATA.PIN_MEMORY,
        drop_last=False,
        persistent_workers=True if config.DATA.NUM_WORKERS > 0 else False,
        prefetch_factor=4 if config.DATA.NUM_WORKERS > 0 else 2,
    )
    
    # Setup mixup / cutmix (disable for MIMIC multi-label)
    mixup_fn = None
    mixup_active = config.AUG.MIXUP > 0 or config.AUG.CUTMIX > 0. or config.AUG.CUTMIX_MINMAX is not None
    if mixup_active and config.DATA.DATASET != 'mimic':
        mixup_fn = Mixup(
            mixup_alpha=config.AUG.MIXUP, cutmix_alpha=config.AUG.CUTMIX, cutmix_minmax=config.AUG.CUTMIX_MINMAX,
            prob=config.AUG.MIXUP_PROB, switch_prob=config.AUG.MIXUP_SWITCH_PROB, mode=config.AUG.MIXUP_MODE,
            label_smoothing=config.MODEL.LABEL_SMOOTHING, num_classes=config.MODEL.NUM_CLASSES)
    
    return dataset_train, dataset_val, dataset_test, data_loader_train, data_loader_val, None, mixup_fn



# def build_loader2(config):
#     config.defrost()
#     dataset_train, config.MODEL.NUM_CLASSES = build_dataset('train',
#                                                             config=config)
#     config.freeze()
#     dataset_val, _ = build_dataset('val', config=config)
#     dataset_test, _ = build_dataset('test', config=config)

#     data_loader_train = torch.utils.data.DataLoader(
#         dataset_train,
#         shuffle=True,
#         batch_size=config.DATA.BATCH_SIZE,
#         num_workers=config.DATA.NUM_WORKERS,
#         pin_memory=config.DATA.PIN_MEMORY,
#         drop_last=True,
#         persistent_workers=True) if dataset_train is not None else None

#     data_loader_val = torch.utils.data.DataLoader(
#         dataset_val,
#         batch_size=config.DATA.BATCH_SIZE,
#         shuffle=False,
#         num_workers=config.DATA.NUM_WORKERS,
#         pin_memory=config.DATA.PIN_MEMORY,
#         drop_last=False,
#         persistent_workers=True) if dataset_val is not None else None

#     data_loader_test = torch.utils.data.DataLoader(
#         dataset_test,
#         batch_size=config.DATA.BATCH_SIZE,
#         shuffle=False,
#         num_workers=config.DATA.NUM_WORKERS,
#         pin_memory=config.DATA.PIN_MEMORY,
#         drop_last=False,
#         persistent_workers=True) if dataset_test is not None else None

#     # setup mixup / cutmix
#     mixup_fn = None
#     mixup_active = config.AUG.MIXUP > 0 or config.AUG.CUTMIX > 0. or config.AUG.CUTMIX_MINMAX is not None
#     if mixup_active:
#         mixup_fn = Mixup(mixup_alpha=config.AUG.MIXUP,
#                          cutmix_alpha=config.AUG.CUTMIX,
#                          cutmix_minmax=config.AUG.CUTMIX_MINMAX,
#                          prob=config.AUG.MIXUP_PROB,
#                          switch_prob=config.AUG.MIXUP_SWITCH_PROB,
#                          mode=config.AUG.MIXUP_MODE,
#                          label_smoothing=config.MODEL.LABEL_SMOOTHING,
#                          num_classes=config.MODEL.NUM_CLASSES)

#     return dataset_train, dataset_val, dataset_test, data_loader_train, \
#         data_loader_val, data_loader_test, mixup_fn

def build_loader2(config):
    config.defrost()
    dataset_train, config.MODEL.NUM_CLASSES = build_dataset('train',
                                                            config=config)
    config.freeze()
    dataset_val, _ = build_dataset('val', config=config)
    dataset_test, _ = build_dataset('test', config=config)

    def _make_loader(dataset_obj, shuffle, drop_last):
        if dataset_obj is None:
            return None
        kwargs = dict(
            dataset=dataset_obj,
            batch_size=config.DATA.BATCH_SIZE,
            shuffle=shuffle,
            num_workers=config.DATA.NUM_WORKERS,
            pin_memory=config.DATA.PIN_MEMORY,
            drop_last=drop_last,
            prefetch_factor=2,
        )
        if config.DATA.NUM_WORKERS > 0:
            kwargs['persistent_workers'] = True
            # use 'spawn' to avoid fork-related issues on some clusters
            kwargs['multiprocessing_context'] = 'spawn'
        return torch.utils.data.DataLoader(**kwargs)

    data_loader_train = _make_loader(dataset_train, shuffle=True, drop_last=True)
    data_loader_val = _make_loader(dataset_val, shuffle=False, drop_last=False)
    data_loader_test = _make_loader(dataset_test, shuffle=False, drop_last=False)

    # setup mixup / cutmix
    mixup_fn = None
    mixup_active = (config.AUG.MIXUP > 0 or config.AUG.CUTMIX > 0.
                    or config.AUG.CUTMIX_MINMAX is not None)
    if mixup_active:
        mixup_fn = Mixup(mixup_alpha=config.AUG.MIXUP,
                         cutmix_alpha=config.AUG.CUTMIX,
                         cutmix_minmax=config.AUG.CUTMIX_MINMAX,
                         prob=config.AUG.MIXUP_PROB,
                         switch_prob=config.AUG.MIXUP_SWITCH_PROB,
                         mode=config.AUG.MIXUP_MODE,
                         label_smoothing=config.MODEL.LABEL_SMOOTHING,
                         num_classes=config.MODEL.NUM_CLASSES)

    return dataset_train, dataset_val, dataset_test, data_loader_train, \
        data_loader_val, data_loader_test, mixup_fn







# def build_loader2(config):
#     import os
#     config.defrost()

#     # Build datasets (this assumes your existing build_dataset handles 'train'/'val'/'test' flags)
#     dataset_train, config.MODEL.NUM_CLASSES = build_dataset('train', config=config)
#     config.freeze()
#     dataset_val, _ = build_dataset('val', config=config)
#     dataset_test, _ = build_dataset('test', config=config)

#     # clamp workers to available CPU cores (keep one core free)
#     max_cpu = max(1, os.cpu_count() or 1)
#     requested = int(getattr(config.DATA, "NUM_WORKERS", 0))
#     num_workers = min(requested, max_cpu - 1) if requested > 0 else 0

#     # DataLoader kwargs common to all loaders
#     dl_kwargs = dict(
#         batch_size=config.DATA.BATCH_SIZE,
#         num_workers=num_workers,
#         pin_memory=bool(getattr(config.DATA, "PIN_MEMORY", True)),
#         prefetch_factor=2 if num_workers > 0 else 2,
#     )

#     # only set persistent_workers if num_workers > 0
#     if num_workers > 0:
#         dl_kwargs["persistent_workers"] = True
#         # safer multiprocessing context on many clusters (avoid fork problems)
#         dl_kwargs["multiprocessing_context"] = "forkserver"

#     # train loader (shuffle True)
#     data_loader_train = torch.utils.data.DataLoader(
#         dataset_train,
#         shuffle=True,
#         drop_last=True,
#         **dl_kwargs
#     ) if dataset_train is not None else None

#     # val loader (no shuffle)
#     data_loader_val = torch.utils.data.DataLoader(
#         dataset_val,
#         shuffle=False,
#         drop_last=False,
#         **dl_kwargs
#     ) if dataset_val is not None else None

#     # test loader (no shuffle)
#     data_loader_test = torch.utils.data.DataLoader(
#         dataset_test,
#         shuffle=False,
#         drop_last=False,
#         **dl_kwargs
#     ) if dataset_test is not None else None

#     # setup mixup / cutmix (leave as before)
#     mixup_fn = None
#     mixup_active = config.AUG.MIXUP > 0 or config.AUG.CUTMIX > 0. or config.AUG.CUTMIX_MINMAX is not None
#     if mixup_active:
#         mixup_fn = Mixup(mixup_alpha=config.AUG.MIXUP,
#                          cutmix_alpha=config.AUG.CUTMIX,
#                          cutmix_minmax=config.AUG.CUTMIX_MINMAX,
#                          prob=config.AUG.MIXUP_PROB,
#                          switch_prob=config.AUG.MIXUP_SWITCH_PROB,
#                          mode=config.AUG.MIXUP_MODE,
#                          label_smoothing=config.MODEL.LABEL_SMOOTHING,
#                          num_classes=config.MODEL.NUM_CLASSES)

#     return dataset_train, dataset_val, dataset_test, data_loader_train, \
#         data_loader_val, data_loader_test, mixup_fn

















def build_dataset(is_train, config):
    transform = build_transform(is_train, config)
    
    if config.DATA.DATASET == 'mimic':
        prefix = 'train' if is_train else 'validate'
        csv_file = os.path.join(
            os.path.dirname(config.DATA.DATA_PATH),
            'mimic-processed',
            f'{prefix}_labels.csv'
        )
        
        # For MIMIC, DATA_PATH should point to the root where 'files' directory exists
        dataset = MIMICCXRDataset(
            csv_file=csv_file,
            data_root=config.DATA.DATA_PATH,
            transform=transform
        )
        nb_classes = 14  # MIMIC has 14 labels
    else:
        # ImageNet or other datasets
        root = os.path.join(config.DATA.DATA_PATH, 'train' if is_train else 'val')
        dataset = datasets.ImageFolder(root, transform=transform)
        nb_classes = 1000
    
    return dataset, nb_classes


def build_transform(is_train, config):
    resize_im = config.DATA.IMG_SIZE > 32
    
    if is_train:
        # Training transform for MIMIC
        transform = create_transform(
            input_size=config.DATA.IMG_SIZE,
            is_training=True,
            color_jitter=config.AUG.COLOR_JITTER if config.AUG.COLOR_JITTER > 0 else None,
            auto_augment=config.AUG.AUTO_AUGMENT if config.AUG.AUTO_AUGMENT != 'none' else None,
            re_prob=config.AUG.REPROB,
            re_mode=config.AUG.REMODE,
            re_count=config.AUG.RECOUNT,
            interpolation=config.DATA.INTERPOLATION,
        )
        if not resize_im:
            # replace RandomResizedCropAndInterpolation with RandomCrop
            transform.transforms[0] = transforms.RandomCrop(config.DATA.IMG_SIZE, padding=4)
        return transform

    t = []
    if resize_im:
        if config.TEST.CROP:
            size = int((256 / 224) * config.DATA.IMG_SIZE)
            t.append(
                transforms.Resize(size, interpolation=transforms.InterpolationMode.BICUBIC),
            )
            t.append(transforms.CenterCrop(config.DATA.IMG_SIZE))
        else:
            t.append(
                transforms.Resize((config.DATA.IMG_SIZE, config.DATA.IMG_SIZE),
                                  interpolation=transforms.InterpolationMode.BICUBIC)
            )

    t.append(transforms.ToTensor())
    t.append(transforms.Normalize(IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD))
    return transforms.Compose(t)



