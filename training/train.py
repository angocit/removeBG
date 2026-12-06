"""Huấn luyện mô hình tách nền trên bộ dữ liệu của bạn.

Ví dụ:
  python training/train.py --data dataset --output runs/my-model --epochs 40 --size 512

Sau khi huấn luyện, chạy export_onnx.py để tạo model.onnx + model.json
rồi nhập vào ứng dụng Tách Nền AI.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
from torch.utils.data import DataLoader, Subset, random_split
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent))

from dataset import MattingDataset  # noqa: E402
from model import build_model  # noqa: E402

MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Huấn luyện mô hình tách nền")
    parser.add_argument("--data", type=Path, required=True, help="Thư mục dataset")
    parser.add_argument("--output", type=Path, required=True, help="Thư mục lưu checkpoint")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--size", type=int, default=512, help="Kích thước ảnh huấn luyện")
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--patience", type=int, default=12, help="Dừng sớm nếu không cải thiện")
    parser.add_argument("--no-pretrained", action="store_true", help="Không dùng trọng số ImageNet")
    parser.add_argument("--resume", type=Path, help="Tiếp tục từ checkpoint .pt")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    return parser.parse_args()


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def choose_device(preference: str) -> torch.device:
    if preference == "cpu":
        return torch.device("cpu")
    if preference == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("Bạn chọn --device cuda nhưng máy không có CUDA khả dụng.")
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def dice_loss(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    prediction = prediction.flatten(1)
    target = target.flatten(1)
    intersection = (prediction * target).sum(dim=1)
    denominator = prediction.sum(dim=1) + target.sum(dim=1)
    dice = (2 * intersection + 1.0) / (denominator + 1.0)
    return 1.0 - dice.mean()


def combined_loss(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return F.binary_cross_entropy(prediction, target) + dice_loss(prediction, target)


def build_loaders(args: argparse.Namespace):
    train_root = args.data
    val_split = train_root / "val" / "images"

    if val_split.is_dir():
        train_dataset = MattingDataset(train_root, "train", args.size, augment=True)
        val_dataset = MattingDataset(train_root, "val", args.size, augment=False)
        train_loader = DataLoader(
            train_dataset,
            batch_size=args.batch,
            shuffle=True,
            num_workers=args.workers,
            pin_memory=torch.cuda.is_available(),
            drop_last=len(train_dataset) > args.batch,
            persistent_workers=args.workers > 0,
        )
        val_loader = DataLoader(
            val_dataset,
            batch_size=args.batch,
            shuffle=False,
            num_workers=args.workers,
            pin_memory=torch.cuda.is_available(),
            persistent_workers=args.workers > 0,
        )
        return train_loader, val_loader

    print("[thông tin] Không có thư mục dataset/val — tự chia 90/10 từ tập train.")
    full_augmented = MattingDataset(train_root, "train", args.size, augment=True)
    full_clean = MattingDataset(train_root, "train", args.size, augment=False)
    count = len(full_augmented)
    if count < 10:
        raise RuntimeError("Cần ít nhất 10 cặp ảnh/mask để chia tập huấn luyện và kiểm tra.")

    val_count = max(2, int(round(count * 0.1)))
    train_count = count - val_count
    generator = torch.Generator().manual_seed(args.seed)
    indices = torch.randperm(count, generator=generator).tolist()

    train_subset = Subset(full_augmented, indices[:train_count])
    val_subset = Subset(full_clean, indices[train_count:])
    train_loader = DataLoader(
        train_subset,
        batch_size=args.batch,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=len(train_subset) > args.batch,
        persistent_workers=args.workers > 0,
    )
    val_loader = DataLoader(
        val_subset,
        batch_size=args.batch,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=args.workers > 0,
    )
    return train_loader, val_loader


@torch.no_grad()
def evaluate(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> tuple[float, float, float]:
    model.eval()
    total_loss = 0.0
    total_dice = 0.0
    total_iou = 0.0
    batches = 0

    for batch in loader:
        images = batch["image"].to(device, non_blocking=True)
        masks = batch["mask"].to(device, non_blocking=True)
        predictions = model(images)
        loss = combined_loss(predictions, masks)

        predicted_binary = (predictions > 0.5).float()
        intersection = (predicted_binary * masks).sum(dim=(1, 2, 3))
        union = predicted_binary.sum(dim=(1, 2, 3)) + masks.sum(dim=(1, 2, 3)) - intersection
        iou = ((intersection + 1e-6) / (union + 1e-6)).mean()
        dice = (2 * intersection + 1e-6) / (
            predicted_binary.sum(dim=(1, 2, 3)) + masks.sum(dim=(1, 2, 3)) + 1e-6
        )
        dice = dice.mean()

        total_loss += float(loss.item())
        total_dice += float(dice.item())
        total_iou += float(iou.item())
        batches += 1

    if batches == 0:
        return 0.0, 0.0, 0.0
    return total_loss / batches, total_dice / batches, total_iou / batches


def main() -> int:
    args = parse_args()
    seed_everything(args.seed)
    args.output.mkdir(parents=True, exist_ok=True)
    device = choose_device(args.device)
    print(f"[thông tin] thiết bị: {device}, kích thước: {args.size}, batch: {args.batch}")

    train_loader, val_loader = build_loaders(args)
    print(f"[thông tin] số batch huấn luyện: {len(train_loader)}, kiểm tra: {len(val_loader)}")

    model = build_model(pretrained=not args.no_pretrained).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    start_epoch = 1
    if args.resume:
        checkpoint = torch.load(args.resume, map_location=device)
        model.load_state_dict(checkpoint["model"])
        if "optimizer" in checkpoint:
            optimizer.load_state_dict(checkpoint["optimizer"])
        start_epoch = int(checkpoint.get("epoch", 0)) + 1
        print(f"[thông tin] tiếp tục từ epoch {start_epoch}")

    config = {
        "arch": "mobilenet_v3_small_unet",
        "size": args.size,
        "mean": MEAN,
        "std": STD,
        "seed": args.seed,
    }

    best_dice = -1.0
    best_epoch = 0
    epochs_without_improvement = 0
    log_path = args.output / "training-log.csv"
    with log_path.open("w", newline="", encoding="utf-8") as log_file:
        writer = csv.writer(log_file)
        writer.writerow(["epoch", "train_loss", "train_dice", "val_loss", "val_dice", "val_iou", "lr", "seconds"])

        for epoch in range(start_epoch, args.epochs + 1):
            started = time.time()
            model.train()
            running_loss = 0.0
            running_dice = 0.0
            batches = 0

            progress = tqdm(train_loader, desc=f"epoch {epoch}/{args.epochs}", leave=False)
            for batch in progress:
                images = batch["image"].to(device, non_blocking=True)
                masks = batch["mask"].to(device, non_blocking=True)

                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                    predictions = model(images)
                    loss = combined_loss(predictions, masks)

                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

                with torch.no_grad():
                    dice = 1.0 - dice_loss(predictions.detach(), masks)
                running_loss += float(loss.item())
                running_dice += float(dice.item())
                batches += 1
                progress.set_postfix(
                    loss=f"{running_loss / batches:.4f}",
                    dice=f"{running_dice / batches:.4f}",
                )

            scheduler.step()
            train_loss = running_loss / max(batches, 1)
            train_dice = running_dice / max(batches, 1)
            val_loss, val_dice, val_iou = evaluate(model, val_loader, device)
            elapsed = time.time() - started
            current_lr = optimizer.param_groups[0]["lr"]

            print(
                f"epoch {epoch:03d} | train loss {train_loss:.4f} dice {train_dice:.4f} "
                f"| val loss {val_loss:.4f} dice {val_dice:.4f} iou {val_iou:.4f} "
                f"| {elapsed:.1f}s"
            )
            writer.writerow(
                [epoch, train_loss, train_dice, val_loss, val_dice, val_iou, current_lr, elapsed]
            )
            log_file.flush()

            checkpoint = {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "epoch": epoch,
                "config": config,
                "val_dice": val_dice,
            }
            torch.save(checkpoint, args.output / "last.pt")

            if val_dice > best_dice:
                best_dice = val_dice
                best_epoch = epoch
                epochs_without_improvement = 0
                torch.save(checkpoint, args.output / "best.pt")
                (args.output / "training-config.json").write_text(
                    json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8"
                )
                print(f"  ↳ đã lưu best.pt (val dice {best_dice:.4f})")
            else:
                epochs_without_improvement += 1
                if epochs_without_improvement >= args.patience:
                    print(f"[thông tin] dừng sớm sau {args.patience} epoch không cải thiện.")
                    break

    print(
        f"Hoàn tất. Best epoch: {best_epoch}, val dice: {best_dice:.4f}. "
        f"Checkpoint: {args.output / 'best.pt'}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
