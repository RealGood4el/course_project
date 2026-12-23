"""Преобразование изображения и рамок формата xmin, ymin, xmax, ymax"""
import torch
from PIL import Image, ImageEnhance

def letterbox(image, boxes, size=320):
    """Сохраняет пропорции"""
    w, h = image.size()
    scale = min(size / w, size / h)
    nw, nh = max(1, round(w * scale)), max(1, round(h*scale))
    left, top = (size - nw) // 2, (size - nh) // 2
    canvas = Image.new('RGB', (size, size), (114, 114, 114))
    canvas.paste(image.resize((nw, nh), Image.Resampling.BILINEAR), (left, top))
    # Фактические масштабы учитывают округление
    sx, sy, = nw / w, nh / h
    new_boxes = [(x1*sx+left, y1*sy+top, x2*sx+left, y2*sy+top)
                 for x1, y1, x2, y2 in boxes]
    return canvas, new_boxes

def augment(image, boxes):

    if torch.rand(()).item() < 0.5:
        image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        w = image.width
        boxes = boxes.clone()
        boxes[:, [0, 2]] = w - boxes[:, [2,0]]
    if torch.rand(()).item() < 0.5:
        factor = 0.8 + 0.4 * torch.rand(()).item()
        image = ImageEnhance.Brightness(image).enhance(factor)
    return image, boxes

def to_tensor(image):
    # RGB -> H, W, C -> C, H, W
    pixels = torch.frombuffer(bytearray(image.tobytes()), dtype=torch.uint8)
    return pixels.reshape(image.height, image.width, 3).permute(2, 0, 1).contiguous().float() / 255.0
