import math
import torch
from config import IMAGE_SIZE, STRIDE
from src.target_encoder import grid_size_for

def aligned_box_iou(a, b):
    """IoU for corresponding boxes with broadcastable leading dimensions."""
    # Half precision can overflow when computing areas in pixels.
    if a.dtype in (torch.float16, torch.bfloat16):
        a = a.float()
    if b.dtype in (torch.float16, torch.bfloat16):
        b = b.float()
    left = torch.maximum(a[..., :2], b[..., :2])
    right = torch.minimum(a[..., 2:], b[..., 2:])
    inter = (right - left).clamp_min(0).prod(dim=-1)
    area_a = (a[..., 2:] - a[..., :2]).clamp_min(0).prod(dim=-1)
    area_b = (b[..., 2:] - b[..., :2]).clamp_min(0).prod(dim=-1)
    return inter / (area_a + area_b - inter).clamp_min(1e-12)


def box_iou(a, b):
    return aligned_box_iou(a[:, None], b[None, :])


def boxes_from_centers(centers, sizes):
    half_size = sizes / 2
    return torch.cat((centers - half_size, centers + half_size), dim=-1)


def decode_box_regression(regression, cells, *, image_size, stride):
    """Convert offsets and log sizes for selected cells to clipped pixel boxes."""
    centers = stride * (cells + regression[..., :2].sigmoid())
    log_sizes = regression[..., 2:].clamp(math.log(0.001 / stride),
                                         math.log(4 * image_size / stride))
    return boxes_from_centers(centers, log_sizes.exp() * stride).clamp(0, image_size)


def nms(boxes, scores, threshold=0.45):
    order = scores.argsort(descending=True, stable=True)
    keep = []
    if order.numel() == 0:
        return order
    overlap = box_iou(boxes, boxes)
    while order.numel():
        index = order[0]
        keep.append(index)
        rest = order[1:]
        order = rest[overlap[index][rest] <= threshold]
    return torch.stack(keep)


@torch.no_grad()
def decode_predictions(predictions, score_threshold=0.0, nms_threshold=0.45, top_k=100, *,
                       image_size=IMAGE_SIZE, stride=STRIDE):
    grid_size = grid_size_for(image_size, stride)
    if predictions.ndim != 4 or tuple(predictions.shape[1:]) != (5, grid_size, grid_size):
        raise ValueError(f"Expected [B, 5, {grid_size}, {grid_size}], got {tuple(predictions.shape)}")
    if not 0 <= score_threshold <= 1 or not 0 <= nms_threshold <= 1:
        raise ValueError("Thresholds must be in [0, 1]")
    if predictions.dtype in (torch.float16, torch.bfloat16):
        predictions = predictions.float()
    if type(top_k) is not int or top_k < 1:
        raise ValueError('top_k must be positive integer')
    results = []
    for item in predictions:
        scores = item[0].sigmoid().flatten()
        scores, indexes = scores.topk(min(top_k, scores.numel()))
        selected = scores >= score_threshold
        scores, indexes = scores[selected], indexes[selected]
        y, x = indexes // grid_size, indexes % grid_size
        cells = torch.stack((x, y), dim=-1)
        boxes = decode_box_regression(item[1:, y, x].T, cells,
                                      image_size=image_size, stride=stride)
        valid = ((boxes[:, 2:] - boxes[:, :2]) > 0).all(dim=1)
        boxes, scores = boxes[valid], scores[valid]
        keep = nms(boxes, scores, nms_threshold)
        results.append({'boxes': boxes[keep], 'scores': scores[keep]})
    return results
