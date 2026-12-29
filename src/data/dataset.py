"""Shared dataset for every part of the project (classifier, autoencoder, CLIP...).

    from src.data.dataset import SignDataset, get_transform
    ds = SignDataset("splits/train.csv", get_transform(64, train=True))
    image, label, class_id = ds[0]      # label = -1 for unseen (TSRD) images

Each image is cropped to its sign bounding box, then resized to a square.
Paths in the CSVs are relative to the project root: run scripts from there.
"""

import csv

from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class SignDataset(Dataset):
    def __init__(self, split_csv, transform=None):
        with open(split_csv, newline="") as f:
            self.rows = list(csv.DictReader(f))
        self.transform = transform
        # Cropped images are kept in memory (~300 MB for all of GTSRB) so the
        # thousands of small PNGs are read from disk only once.
        self.images = [self._load(r) for r in self.rows]

    @staticmethod
    def _load(r):
        with Image.open(r["path"]) as im:
            img = im.convert("RGB")
        box = (int(r["x1"]), int(r["y1"]), int(r["x2"]) + 1, int(r["y2"]) + 1)
        return img.crop(box)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        img = self.images[i]
        if self.transform is not None:
            img = self.transform(img)
        return img, int(self.rows[i]["label"]), int(self.rows[i]["class_id"])


def get_transform(size, train=False, normalize=True):
    """Resize to size x size; for training add small rotations, shifts, colour changes.

    No horizontal flip: it would turn "Turn left ahead" into "Turn right ahead".
    """
    t = [transforms.Resize((size, size))]
    if train:
        t += [
            transforms.RandomAffine(degrees=10, translate=(0.1, 0.1), scale=(0.9, 1.1)),
            transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.3),
        ]
    t.append(transforms.ToTensor())
    if normalize:
        t.append(transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD))
    return transforms.Compose(t)
