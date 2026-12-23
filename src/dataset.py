from pathlib import Path
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from config import IMAGE_SIZE, STRIDE
from src.transform import augment, to_tensor
from src.target_encoder import encode_targets, grid_size_for

class RobotDataset(Dataset):
    def __init__(self, root, split='train', use_augmentation=False, gaussian_sigma=0.0, *,
                 image_size=IMAGE_SIZE, stride=STRIDE):
        self.root = Path(root)
        self.image_size = image_size
        self.stride = stride
        self.grid_size = grid_size_for(image_size, stride)
        if not 0 <= gaussian_sigma <= 3:
            raise ValueError("Gaussian sigma must be in [0, 3]")
        if split not in {'train', 'val', 'test'}:
            raise ValueError(f'Неизвестная выборка: {split}')
        if use_augmentation and split != 'train':
            raise ValueError('Аугментация разрешена только при обучении')
        self.use_augmentation = use_augmentation
        self.gaussian_sigma = gaussian_sigma
        images = pd.read_csv(self.root/'images.csv', dtype={'image_id': str})
        self.images = images[images['split'] == split].reset_index(drop=True)
        annotations = pd.read_csv(self.root/'annotations.csv', dtype={'image_id': str})
        self.boxes = {
            key: torch.tensor(group[['xmin', 'ymin', 'xmax', 'ymax']].values.tolist(), dtype=torch.float32)
            for key, group in annotations.groupby('image_id')
        }
        if len(self.images) == 0:
            raise ValueError(f'Выборка {split} пуста')

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        row = self.images.iloc[index]
        with Image.open(self.root/row['path']) as opened:
            image = opened.convert('RGB')
        if image.size != (self.image_size, self.image_size):
            raise ValueError(f'Неожиданное разрешение: {row["path"]}: {image.size}, ожидается {self.image_size}×{self.image_size}')
        boxes = self.boxes.get(row['image_id'], torch.empty((0, 4))).clone()
        if self.use_augmentation:
            image, boxes = augment(image, boxes)
        targets, collisions = encode_targets(
            boxes, gaussian_sigma=self.gaussian_sigma,
            image_size=self.image_size, stride=self.stride
        )
        return {'image': to_tensor(image), 'targets': targets, 'boxes':boxes,
                'image_id': row['image_id'], 'collisions': collisions}


def collate_batch(samples):
    """Объединение тензоров фикс. размеров, рамки будут оставаться списком"""
    return {'images': torch.stack([s['image'] for s in samples]),
            'targets': torch.stack([s['targets'] for s in samples]),
            'boxes': [s['boxes'] for s in samples],
            'images_ids': [s['image_id'] for s in samples],
            'collisions': sum([s['collisions'] for s in samples]),}

