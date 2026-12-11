import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from pycocotools.coco import COCO
from torch.utils.data import Dataset


def image_tensor(image, size):
    image = image.convert("RGB").resize((size[1], size[0]), Image.Resampling.BILINEAR)
    return torch.from_numpy(np.array(image, dtype=np.float32).transpose(2, 0, 1).copy()) / 255.0


class CocoBinaryDataset(Dataset):
    def __init__(self, images, annotations, classes, size, flip=0.0, seed=42):
        self.images = Path(images)
        if not self.images.is_dir():
            raise FileNotFoundError(f"Image directory not found: {self.images}")
        self.coco = COCO(str(annotations))
        categories = {c["name"]: c["id"] for c in self.coco.cats.values()}
        missing = set(classes) - categories.keys()
        if missing:
            raise ValueError(f"Unknown COCO classes: {sorted(missing)}; available: {sorted(categories)}")
        self.category_ids = {categories[name] for name in classes}
        # Deliberately keep ALL images, including negatives.
        self.ids = sorted(self.coco.imgs)
        if not self.ids:
            raise ValueError(f"No images in annotations: {annotations}")
        example = self.images / self.coco.imgs[self.ids[0]]["file_name"]
        if not example.is_file():
            raise FileNotFoundError(f"Image not found: {example}. Set the directory containing JPGs directly.")
        self.size, self.flip, self.seed, self.epoch = tuple(size), flip, seed, 0
        # Retain only required metadata: Windows spawn would otherwise copy every annotation.
        self.annotations = {
            image_id: [a for a in self.coco.imgToAnns.get(image_id, [])
                       if a["category_id"] in self.category_ids]
            for image_id in self.ids
        }
        self.coco.anns = {}
        self.coco.imgToAnns = {}
        self.coco.catToImgs = {}
        self.coco.dataset = {}

    def __len__(self):
        return len(self.ids)

    def mask(self, image_id):
        info = self.coco.imgs[image_id]
        result = np.zeros((info["height"], info["width"]), dtype=np.uint8)
        for annotation in self.annotations[image_id]:
            # Official COCO decoder supports polygons, compressed/uncompressed RLE,
            # including crowd annotations. Every selected instance joins the union.
            decoded = self.coco.annToMask(annotation)
            if decoded.shape != result.shape:
                raise ValueError(f"Mask dimensions mismatch for annotation {annotation['id']}")
            result |= (decoded > 0).astype(np.uint8)
        return result

    def __getitem__(self, index):
        return self.get_sample(index, augment=True)

    def get_sample(self, index, augment=False):
        """Read an aligned image/mask; previews bypass training augmentation."""
        image_id = self.ids[index]
        info = self.coco.imgs[image_id]
        with Image.open(self.images / info["file_name"]) as source:
            if source.size != (info["width"], info["height"]):
                raise ValueError(f"Image dimensions mismatch: {info['file_name']}")
            image = image_tensor(source, self.size)
        mask = Image.fromarray(self.mask(image_id)).resize(
            (self.size[1], self.size[0]), Image.Resampling.NEAREST)
        mask = torch.from_numpy(np.array(mask, dtype=np.float32).copy()).unsqueeze(0)
        # Stateless per-image/epoch augmentation: independent of worker scheduling.
        rng = random.Random(self.seed + self.epoch * 1_000_003 + image_id)
        if augment and rng.random() < self.flip:
            image, mask = image.flip(-1), mask.flip(-1)
        return image, mask
