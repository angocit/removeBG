"""Đọc cặp ảnh gốc + mask alpha để huấn luyện.

Cấu trúc thư mục:
  dataset/
    train/
      images/  (*.jpg, *.jpeg, *.png, *.webp, *.bmp)
      masks/   (*.png)  — trắng = chủ thể, đen = nền, xám = alpha bán phần
    val/
      images/
      masks/
"""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageEnhance
from torch.utils.data import Dataset

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
MASK_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def _find_mask(mask_dir: Path, stem: str) -> Path | None:
    for extension in MASK_EXTENSIONS:
        candidate = mask_dir / (stem + extension)
        if candidate.is_file():
            return candidate
    return None


class MattingDataset(Dataset):
    def __init__(
        self,
        root: str | Path,
        split: str = "train",
        size: int = 512,
        augment: bool = True,
    ) -> None:
        self.root = Path(root)
        self.split = split
        self.size = size
        self.augment = augment
        self.image_dir = self.root / split / "images"
        self.mask_dir = self.root / split / "masks"

        if not self.image_dir.is_dir():
            raise FileNotFoundError(f"Không thấy thư mục ảnh: {self.image_dir}")
        if not self.mask_dir.is_dir():
            raise FileNotFoundError(f"Không thấy thư mục mask: {self.mask_dir}")

        self.items: list[tuple[Path, Path]] = []
        missing_masks: list[str] = []
        for image_path in sorted(self.image_dir.iterdir()):
            if image_path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            mask_path = _find_mask(self.mask_dir, image_path.stem)
            if mask_path is None:
                missing_masks.append(image_path.name)
                continue
            self.items.append((image_path, mask_path))

        if missing_masks:
            print(
                f"[cảnh báo] {len(missing_masks)} ảnh không có mask và bị bỏ qua, "
                f" ví dụ: {', '.join(missing_masks[:3])}"
            )
        if not self.items:
            raise RuntimeError(
                f"Không có cặp ảnh/mask hợp lệ trong {self.root / split}. "
                "Xem training/README.md để biết cách đặt tên tệp."
            )

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        image_path, mask_path = self.items[index]

        image = Image.open(image_path).convert("RGB")
        mask = Image.open(mask_path).convert("L")

        if self.augment and random.random() < 0.5:
            image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            mask = mask.transpose(Image.Transpose.FLIP_LEFT_RIGHT)

        if self.augment:
            image = ImageEnhance.Brightness(image).enhance(
                random.uniform(0.85, 1.15)
            )
            image = ImageEnhance.Contrast(image).enhance(random.uniform(0.85, 1.15))
            image = ImageEnhance.Color(image).enhance(random.uniform(0.85, 1.15))

        image = image.resize((self.size, self.size), Image.Resampling.BILINEAR)
        mask = mask.resize((self.size, self.size), Image.Resampling.BILINEAR)

        image_np = np.asarray(image, dtype=np.float32) / 255.0
        image_np = (image_np - np.asarray(IMAGENET_MEAN, dtype=np.float32)) / np.asarray(
            IMAGENET_STD, dtype=np.float32
        )
        image_tensor = torch.from_numpy(image_np).permute(2, 0, 1).contiguous()

        mask_np = np.asarray(mask, dtype=np.float32) / 255.0
        mask_tensor = torch.from_numpy(mask_np).unsqueeze(0).contiguous()

        return {"image": image_tensor, "mask": mask_tensor}
