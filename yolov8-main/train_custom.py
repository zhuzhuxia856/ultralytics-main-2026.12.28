from __future__ import annotations

import argparse
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
WORKSPACE_ROOT = ROOT.parent
DEFAULT_DATA = WORKSPACE_ROOT / "shujuzengqiang" / "data.yaml"

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ultralytics import YOLO


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a YOLOv8 model on a custom dataset."
    )
    parser.add_argument(
        "--data",
        default=str(DEFAULT_DATA),
        help="Path to your dataset YAML file, for example datasets/my_data.yaml",
    )
    parser.add_argument(
        "--model",
        default="yolov8n.pt",
        help="Pretrained weights or model YAML, for example yolov8n.pt or ultralytics/models/v8/yolov8n.yaml",
    )
    parser.add_argument("--epochs", type=int, default=150, help="Number of training epochs")
    parser.add_argument("--imgsz", type=int, default=640, help="Training image size")
    parser.add_argument("--batch", type=int, default=16, help="Batch size")
    parser.add_argument(
        "--device",
        default="0",
        help="CUDA device id like 0, 0,1 or cpu",
    )
    parser.add_argument("--workers", type=int, default=0, help="Number of dataloader workers")
    parser.add_argument(
        "--project",
        default="runs/train",
        help="Directory used to save training results",
    )
    parser.add_argument(
        "--name",
        default="custom_yolov8",
        help="Experiment name under the project directory",
    )
    parser.add_argument(
        "--patience",
        type=int,
        default=30,
        help="Early stopping patience",
    )
    parser.add_argument(
        "--pretrained",
        action="store_true",
        help="Enable pretrained initialization when building from a YAML model file",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume training from the last checkpoint",
    )
    return parser.parse_args()


def resolve_path(value: str) -> str:
    path = Path(value)
    if path.is_absolute():
        return str(path)

    root_path = (ROOT / path).resolve()
    if root_path.exists():
        return str(root_path)

    return str(path)


def main() -> None:
    args = parse_args()

    data_path = Path(resolve_path(args.data))
    if not data_path.exists():
        raise FileNotFoundError(f"Dataset YAML not found: {data_path}")

    model_path = resolve_path(args.model)
    project_path = Path(resolve_path(args.project))
    project_path.mkdir(parents=True, exist_ok=True)

    print("Training settings")
    print(f"  repo   : {ROOT}")
    print(f"  data   : {data_path}")
    print(f"  model  : {model_path}")
    print(f"  epochs : {args.epochs}")
    print(f"  imgsz  : {args.imgsz}")
    print(f"  batch  : {args.batch}")
    print(f"  device : {args.device}")
    print(f"  workers: {args.workers}")
    print(f"  save   : {project_path / args.name}")

    model = YOLO(model_path)
    model.train(
        data=str(data_path),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        project=str(project_path),
        name=args.name,
        patience=args.patience,
        pretrained=args.pretrained,
        resume=args.resume,
    )


if __name__ == "__main__":
    main()
