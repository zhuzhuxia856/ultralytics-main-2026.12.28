import os
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / ".ultralytics"))
Path(os.environ["YOLO_CONFIG_DIR"]).mkdir(parents=True, exist_ok=True)

from ultralytics import YOLO


if __name__ == "__main__":
    model_yaml = ROOT / "ultralytics" / "cfg" / "models" / "11" / "yolo11-iEMA-Wtconv-slimneck.yaml"
    weights = ROOT / "yolo11n.pt"
    data_yaml = ROOT / "shujuzengqiang" / "data.yaml"

    for p in (model_yaml, weights, data_yaml):
        if not p.exists():
            raise FileNotFoundError(f"Required file not found: {p}")

    # Build from yaml then load pretrained weights.
    model = YOLO(str(model_yaml))
    model.load(str(weights))

    device = "0"
    try:
        import torch

        if not torch.cuda.is_available():
            device = "cpu"
    except Exception:
        device = "cpu"

    model.train(
        data=str(data_yaml),
        cache=False,        
        imgsz=640,
        epochs=150,
        single_cls=True,
        batch=5,
        close_mosaic=10,
        workers=0,
        device=device,
        optimizer="SGD",
        amp=False,
        project="runs/train",
        name="yolo11-iEMA-Wtconv-slimneck",
        patience=30,
    )
