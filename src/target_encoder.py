"""Кодирование рамок в целевой тензор [5, G, G]."""
import math
import torch
from config import IMAGE_SIZE, STRIDE

def grid_size_for(image_size, stride):
    """Размер квадратной сетки для целочисленного пространственного шага."""
    if (type(image_size) is not int or type(stride) is not int
            or image_size <= 0 or stride <= 0 or image_size % stride):
        raise ValueError("image_size and stride must be positive integers; image_size must be divisible by stride")
    return image_size // stride


def draw_gaussian(heatmap, ix, iy, sigma):
    height, width = heatmap.shape
    radius = math.ceil(3 * sigma)

    x0 = max(0, ix - radius)
    x1 = min(width, ix + radius + 1)

    y0 = max(0, iy - radius)
    y1 = min(height, iy + radius + 1)

    x = torch.arange(x0, x1, dtype=heatmap.dtype,
                     device=heatmap.device) - ix

    y = torch.arange(y0, y1, dtype=heatmap.dtype,
                     device=heatmap.device) - iy

    distance_squared = (
        x[None, :] ** 2 + y[:, None] ** 2
    )

    gaussian = torch.exp(
        -distance_squared / (2 * sigma ** 2)
    )

    heatmap[y0:y1, x0:x1] = torch.maximum(
        heatmap[y0:y1, x0:x1],
        gaussian
    )

def encode_targets(boxes, gaussian_sigma=0.0, *, image_size=IMAGE_SIZE, stride=STRIDE):
    grid_size = grid_size_for(image_size, stride)
    if boxes.ndim != 2 or boxes.shape[1] != 4:
        raise ValueError("boxes must have shape [N, 4]")

    if not 0 <= gaussian_sigma <= 3:
        raise ValueError('Gaussian sigma must be in [0, 3]')
    target = torch.zeros((5, grid_size, grid_size), dtype=torch.float32)

    areas = ((boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1]))
    collisions = 0
    centers = []

    for k in torch.argsort(areas, descending=True, stable=True).tolist():
        x1, y1, x2, y2 = boxes[k].tolist()

        if not (0 <= x1 < x2 <= image_size and 0 <= y1 < y2 <= image_size):
            raise ValueError(f'Некорректная рамка: {boxes[k]}')

        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        gx, gy = cx / stride, cy / stride
        ix, iy = int(gx), int(gy)

        if target[0, iy, ix] == 1:
            collisions += 1
            continue

        target[:, iy, ix] = torch.tensor([
            1.0,
            gx - ix,
            gy - iy,
            math.log((x2 - x1) / stride),
            math.log((y2 - y1) / stride)
        ], dtype=torch.float32)

        centers.append((ix, iy))

    # Формирование гауссовых карт
    if gaussian_sigma > 0:
        for ix, iy in centers:
            draw_gaussian(target[0], ix, iy, gaussian_sigma)
    return target, collisions
