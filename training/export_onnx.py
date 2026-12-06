"""Xuất checkpoint PyTorch sang ONNX và tạo manifest cho ứng dụng.

Ví dụ:
  python training/export_onnx.py --checkpoint runs/my-model/best.pt \
      --output runs/my-model/export --name "Mô hình sản phẩm" --install

Nếu dùng --install, mô hình được chép vào:
  %LOCALAPPDATA%\\RemoveBg\\models\\custom\\<id>\\
và sẽ xuất hiện trong danh sách mô hình của ứng dụng ngay lần mở tiếp theo.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
import unicodedata
from pathlib import Path

import torch

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

sys.path.insert(0, str(Path(__file__).resolve().parent))

from model import build_model  # noqa: E402

MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Xuất mô hình tách nền sang ONNX")
    parser.add_argument("--checkpoint", type=Path, required=True, help="best.pt hoặc last.pt")
    parser.add_argument("--output", type=Path, required=True, help="Thư mục chứa model.onnx")
    parser.add_argument("--name", default="", help="Tên hiển thị trong ứng dụng")
    parser.add_argument("--id", default="", help="Mã mô hình (tự sinh nếu bỏ trống)")
    parser.add_argument("--description", default="Mô hình tách nền huấn luyện riêng.")
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument("--install", action="store_true", help="Chép vào thư mục mô hình của ứng dụng")
    return parser.parse_args()


def slugify(text: str, fallback: str) -> str:
    normalized = unicodedata.normalize("NFKD", text)
    ascii_text = normalized.encode("ascii", "ignore").decode("ascii").lower()
    slug = re.sub(r"[^a-z0-9\-_]+", "-", ascii_text)
    slug = re.sub(r"-{2,}", "-", slug).strip("-")
    return slug[:60] or fallback


def main() -> int:
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    config = checkpoint.get("config", {})
    size = int(config.get("size", 512))
    mean = config.get("mean", MEAN)
    std = config.get("std", STD)

    model = build_model(pretrained=False)
    model.load_state_dict(checkpoint["model"])
    model.eval()

    dummy = torch.randn(1, 3, size, size)
    onnx_path = args.output / "model.onnx"

    export_kwargs = dict(
        input_names=["input"],
        output_names=["mask"],
        opset_version=args.opset,
        do_constant_folding=True,
    )
    try:
        torch.onnx.export(model, dummy, str(onnx_path), dynamo=False, **export_kwargs)
    except TypeError:
        torch.onnx.export(model, dummy, str(onnx_path), **export_kwargs)

    print(f"Đã xuất ONNX: {onnx_path} ({onnx_path.stat().st_size / 1e6:.1f} MB)")

    # Kiểm tra nhanh bằng onnxruntime nếu đã cài.
    try:
        import onnxruntime as ort

        session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        import numpy as np

        test = np.random.randn(1, 3, size, size).astype("float32")
        result = session.run(None, {session.get_inputs()[0].name: test})[0]
        print(
            f"Kiểm tra ONNX: shape={result.shape}, "
            f"min={float(result.min()):.3f}, max={float(result.max()):.3f}"
        )
    except ImportError:
        print("[thông tin] Chưa cài onnxruntime — bỏ qua bước kiểm tra ONNX.")

    name = args.name.strip() or args.checkpoint.parent.name
    model_id = slugify(args.id or name, fallback="custom-model")
    manifest = {
        "Id": model_id,
        "Name": name,
        "Description": args.description,
        "FileName": "model.onnx",
        "InputWidth": size,
        "InputHeight": size,
        "Mean": mean,
        "Std": std,
        "PostProcess": "MinMax",
        "OutputName": "mask",
        "Invert": False,
        "SizeBytes": onnx_path.stat().st_size,
        "License": "Mô hình cá nhân",
    }
    manifest_path = args.output / "model.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"Đã tạo manifest: {manifest_path}")

    if args.install:
        local_app_data = Path(os.environ.get("LOCALAPPDATA", Path.home()))
        target = local_app_data / "RemoveBg" / "models" / "custom" / model_id
        target.mkdir(parents=True, exist_ok=True)
        shutil.copy2(onnx_path, target / "model.onnx")
        shutil.copy2(manifest_path, target / "model.json")
        print(f"Đã cài vào ứng dụng: {target}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
