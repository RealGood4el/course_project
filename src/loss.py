"""Grid-size-independent loss, compatible with binary and soft center targets."""
import math
import torch
from torch import nn
from torch.nn import functional as F
import config as cfg
from src.decoder import aligned_box_iou, boxes_from_centers, decode_box_regression
from src.target_encoder import grid_size_for


def validate_quality_targets(mix, focal_gamma, gaussian_sigma=0.0):
    if not 0 <= mix <= 1:
        raise ValueError('--quality-target-mix must be in [0, 1]')
    if mix > 0 and (focal_gamma != 0 or gaussian_sigma != 0):
        raise ValueError('--quality-target-mix requires --focal-gamma 0 and --gaussian-sigma 0')


class DetectionLoss(nn.Module):
    def __init__(self, offset_weight=cfg.OFFSET_WEIGHT,
                 size_weight=cfg.SIZE_WEIGHT,
                 negative_weight=cfg.NEGATIVE_WEIGHT,
                 focal_gamma=cfg.FOCAL_GAMMA,
                 smooth_l1_beta=cfg.SMOOTH_L1_BETA,
                 hard_negative_fraction=0.10,
                 hard_negative_mix=0.0, *,
                 quality_target_mix=0.0,
                 image_size=cfg.IMAGE_SIZE, stride=cfg.STRIDE):
        super().__init__()
        for name, value in (('offset_weight', offset_weight), ('size_weight', size_weight),
                            ('negative_weight', negative_weight), ('focal_gamma', focal_gamma),
                            ('smooth_l1_beta', smooth_l1_beta)):
            if not math.isfinite(value) or value < 0:
                raise ValueError(f'Invalid {name}: {value}')
        if negative_weight == 0:
            raise ValueError('negative_weight must be positive')
        if not 0.0 < hard_negative_fraction <= 1.0:
            raise ValueError('hard_negative_fraction must be in (0, 1]')
        if not 0.0 <= hard_negative_mix <= 1.0:
            raise ValueError('hard_negative_mix must be in [0, 1]')
        validate_quality_targets(quality_target_mix, focal_gamma)
        self.hard_negative_fraction = hard_negative_fraction
        self.hard_negative_mix = hard_negative_mix
        self.offset_weight = offset_weight
        self.size_weight = size_weight
        self.negative_weight = negative_weight
        self.focal_gamma = focal_gamma
        self.smooth_l1_beta = smooth_l1_beta
        self.quality_target_mix = quality_target_mix
        self.image_size = image_size
        self.stride = stride
        self.grid_size = grid_size_for(image_size, stride) if quality_target_mix else None

    @torch.no_grad()
    def quality_targets(self, prediction, target, positive):
        if target.shape[-2:] != (self.grid_size, self.grid_size):
            raise ValueError('Quality target grid does not match image_size / stride')
        # Use the same geometry as inference. Only labeled centers get IoU targets.
        batch, y, x = positive.nonzero(as_tuple=True)
        cells = torch.stack((x, y), dim=-1)
        predicted = prediction.permute(0, 2, 3, 1)[batch, y, x, 1:]
        encoded = target.permute(0, 2, 3, 1)[batch, y, x, 1:]
        predicted_boxes = decode_box_regression(predicted, cells,
                                                image_size=self.image_size, stride=self.stride)
        centers = self.stride * (cells + encoded[:, :2])
        target_boxes = boxes_from_centers(centers, self.stride * encoded[:, 2:].exp())
        iou = aligned_box_iou(predicted_boxes, target_boxes).clamp(0, 1)
        confidence = target[:, 0].clone()
        confidence[batch, y, x] = 1 - self.quality_target_mix * (1 - iou)
        return confidence

    def forward(self, prediction, target):
        if prediction.ndim != 4 or prediction.shape[1] != 5 or prediction.shape != target.shape:
            raise ValueError('Expected matching [B,5,H,W] tensors')
        # Reductions and logits loss in FP32 for half precision training.
        if prediction.dtype in (torch.float16, torch.bfloat16):
            prediction = prediction.float()
        target = target.to(dtype=prediction.dtype)
        mask = target[:, 0] == 1.0
        negative = ~mask
        if (self.focal_gamma > 0 or self.quality_target_mix > 0) and ((target[:, 0] != 0) & negative).any():
            raise ValueError('Focal loss and IoU-based targets require binary encoded targets')
        confidence = target[:, 0]
        if self.quality_target_mix > 0:
            confidence = self.quality_targets(prediction, target, mask)
        bce = F.binary_cross_entropy_with_logits(prediction[:, 0], confidence, reduction='none')
        if self.focal_gamma > 0:
            bce = (1.0 - torch.exp(-bce)).pow(self.focal_gamma) * bce
        n_pos = mask.sum().clamp_min(1)
        obj_pos = (bce * mask).sum() / n_pos
        obj_neg = (bce * negative).sum() / negative.sum().clamp_min(1)
        if self.training and self.hard_negative_mix > 0:
            losses = bce.flatten(1)
            background = (target[:, 0] == 0).flatten(1)
            counts = background.sum(dim=1)
            n_hard = (counts * self.hard_negative_fraction).ceil().long()
            max_k = math.ceil(losses.shape[1] * self.hard_negative_fraction)
            hardest = losses.masked_fill(~background, -torch.inf)
            hardest = hardest.topk(max_k, dim=1, sorted=True).values
            selected = torch.arange(max_k, device=losses.device)[None, :] < n_hard[:, None]
            per_image = hardest.masked_fill(~selected, 0).sum(dim=1)
            per_image = per_image / n_hard.clamp_min(1)
            n_valid = (n_hard > 0).sum()
            hard_neg = per_image.sum() / n_valid.clamp_min(1)
            hard_neg = torch.where(n_valid > 0, hard_neg, obj_neg)
            obj_neg = torch.lerp(obj_neg, hard_neg, self.hard_negative_mix)
        obj = obj_pos + self.negative_weight * obj_neg
        # Only true center cells carry regression targets.
        offset = F.smooth_l1_loss(prediction[:, 1:3].sigmoid(), target[:, 1:3],
                                 reduction='none', beta=self.smooth_l1_beta)
        size = F.smooth_l1_loss(prediction[:, 3:5], target[:, 3:5],
                               reduction='none', beta=self.smooth_l1_beta)
        offset = (offset * mask.unsqueeze(1)).sum() / (2 * n_pos)
        size = (size * mask.unsqueeze(1)).sum() / (2 * n_pos)
        total = obj + self.offset_weight * offset + self.size_weight * size
        return total, {'object': obj.detach(), 'offset': offset.detach(), 'size': size.detach()}
