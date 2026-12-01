# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#

from logging import getLogger

from PIL import ImageFilter
from timm.data.random_erasing import RandomErasing
import torch
import torchvision.transforms as transforms

_GLOBAL_SEED = 0
logger = getLogger()

def make_context_noise(enable=None, prob=0.5, min_count=1, max_count=4, min_area=0.01, max_area=0.08):
    """Random erasing with per-pixel N(0, 1) noise, for the NORMALISED context view only."""
    if enable:
        return RandomErasing(probability=prob, mode='pixel', min_count=min_count, max_count=max_count,
                         min_area=min_area, max_area=max_area, device='cpu')
    return None

def make_augmentations(    
        color_jitter=1.0,
        color_distortion=False,
        gaussian_blur=False,
        normalization=((0.485, 0.456, 0.406),
                       (0.229, 0.224, 0.225))):
    """ Photometric augmentations + normalisation of a [0, 1] image tensor.

    Applied to each view separately, AFTER the frequency corruption of the
    context view (so the jitter acts on [0, 1] values and Normalize comes last).
    Geometric augmentations (flips) are in make_transforms: they must be the same
    for the context and the target view, whose patches are matched by position. """
    def get_color_distortion(s=1.0):
        # s is the strength of color distortion.
        color_jitter = transforms.ColorJitter(0.8*s, 0.8*s, 0.8*s, 0.2*s)
        rnd_color_jitter = transforms.RandomApply([color_jitter], p=0.8)
        rnd_gray = transforms.RandomGrayscale(p=0.2)
        color_distort = transforms.Compose([
            rnd_color_jitter,
            rnd_gray])
        return color_distort
    
    augmentator_list = []
    if color_distortion:
        augmentator_list += [get_color_distortion(s=color_jitter)]
    augmentator_list += [transforms.Normalize(normalization[0], normalization[1])]

    if gaussian_blur:   # tensor version of the PIL GaussianBlur below: sigma ~ U[0.1, 2], p = 0.5
        augmentator_list += [transforms.RandomApply(
            [transforms.GaussianBlur(kernel_size=23, sigma=(0.1, 2.0))], p=0.5)]

    augmentator = transforms.Compose(augmentator_list)
    return augmentator

def make_transforms(
    crop_size=224,
    crop_scale=(0.3, 1.0),
    resize=False,
    horizontal_flip=False,
    vertical_flip=False,
):
    """ Geometric part of the pipeline, shared by the context and target views:
    crop, flips, ToTensor ([0, 1]). No normalisation: see make_augmentations. """
    logger.info('making imagenet data transforms')
    transform_list = []
    if resize:
        transform_list += [transforms.RandomResizedCrop(crop_size, scale=crop_scale)]
    if horizontal_flip:
        transform_list += [transforms.RandomHorizontalFlip()]
    if vertical_flip:
        transform_list += [transforms.RandomVerticalFlip()]
    transform_list += [transforms.ToTensor()] # normalizes to [0,1]
    transform = transforms.Compose(transform_list)
    return transform


class GaussianBlur(object):
    def __init__(self, p=0.5, radius_min=0.1, radius_max=2.):
        self.prob = p
        self.radius_min = radius_min
        self.radius_max = radius_max

    def __call__(self, img):
        if torch.bernoulli(torch.tensor(self.prob)) == 0:
            return img

        radius = self.radius_min + torch.rand(1) * (self.radius_max - self.radius_min)
        return img.filter(ImageFilter.GaussianBlur(radius=radius))
