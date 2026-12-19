"""Fine-tune a YOLO11 ball detector on the dataset from make_yolo_dataset.py.

    python scripts/train_ball.py --data data/yolo-ball/data.yaml --epochs 100

Needs `ultralytics` and a CUDA build of PyTorch (see ml/README.md). The ball is
only about 20-40 px wide in 1080p film, so training runs at imgsz 1280 rather
than the default 640: at 640 a far ball shrinks to ~6-12 px and mostly vanishes
in the backbone's downsampling.
"""

from __future__ import annotations

import argparse
from pathlib import Path


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data", required=True, help="data.yaml from make_yolo_dataset.py")
    ap.add_argument("--model", default="n", choices=list("nsmlx"), help="YOLO11 size (default n)")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch", type=int, default=8, help="lower it if the GPU runs out of memory")
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--device", default="0", help="GPU index, or 'cpu'")
    ap.add_argument("--project", default="runs/ball", help="output folder (git-ignored)")
    ap.add_argument("--name", default="yolo11")
    ap.add_argument("--workers", type=int, default=4, help="data loader workers (Windows: 0-4)")
    return ap


def train_kwargs(args: argparse.Namespace) -> dict[str, object]:
    device: int | str = int(args.device) if args.device.isdigit() else args.device
    return {
        "data": args.data,
        "imgsz": args.imgsz,
        "epochs": args.epochs,
        "batch": args.batch,
        "device": device,
        "project": args.project,
        "name": args.name,
        "workers": args.workers,
        "patience": 30,  # stop when val mAP stalls this many epochs
        # Small object: keep the ball whole and its colour honest.
        "mosaic": 1.0,  # more balls per batch at varied scales
        "close_mosaic": 10,  # last epochs on plain frames, like inference
        "scale": 0.3,  # modest zoom; large zoom-out makes far balls a few pixels
        "translate": 0.1,
        "degrees": 0.0,
        "shear": 0.0,
        "perspective": 0.0,
        "fliplr": 0.5,  # a pool mirrored left-right is still a pool
        "flipud": 0.0,  # upside down is not: sky and water swap
        "hsv_h": 0.01,  # ball yellow is a strong cue; barely shift hue
        "hsv_s": 0.5,
        "hsv_v": 0.3,
        "mixup": 0.0,
    }


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    from ultralytics import YOLO  # lazy: optional dependency

    model = YOLO(f"yolo11{args.model}.pt")  # COCO-pretrained, downloaded on first use
    results = model.train(**train_kwargs(args))
    save_dir = Path(getattr(results, "save_dir", None) or model.trainer.save_dir)
    best = save_dir / "weights" / "best.pt"
    print(f"best weights: {best.resolve()}")
    print(f"next: python -m cliptread_ml detect-shots VIDEO --detector yolo --weights {best}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
