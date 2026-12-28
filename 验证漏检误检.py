# find_fp_fn_val.py
import os
import shutil
from pathlib import Path
import csv
import math

import cv2
import numpy as np
from ultralytics import YOLO


IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp")


def yolo_xywhn_to_xyxy_abs(xywhn, w, h):
    """xywhn: (x_center, y_center, width, height) normalized -> xyxy absolute"""
    xc, yc, bw, bh = xywhn
    x1 = (xc - bw / 2) * w
    y1 = (yc - bh / 2) * h
    x2 = (xc + bw / 2) * w
    y2 = (yc + bh / 2) * h
    return np.array([x1, y1, x2, y2], dtype=np.float32)


def iou_xyxy(a, b):
    """a, b: [x1,y1,x2,y2]"""
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)
    iw = max(0.0, inter_x2 - inter_x1)
    ih = max(0.0, inter_y2 - inter_y1)
    inter = iw * ih
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return 0.0 if union <= 0 else float(inter / union)


def load_gt_yolo_label(label_path: Path):
    """
    Return list of (cls, xywhn) from YOLO txt.
    Each line: cls x y w h (normalized)
    """
    gts = []
    if not label_path.exists():
        return gts
    txt = label_path.read_text(encoding="utf-8").strip().splitlines()
    for line in txt:
        if not line.strip():
            continue
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        cls = int(float(parts[0]))
        xywhn = tuple(float(x) for x in parts[1:5])
        gts.append((cls, xywhn))
    return gts


def match_preds_to_gts(pred_boxes, gt_boxes, iou_thr=0.5):
    """
    pred_boxes: list of dict {box:[x1,y1,x2,y2], conf:float}
    gt_boxes:   list of dict {box:[x1,y1,x2,y2]}
    One-to-one greedy matching by best IoU.
    Returns: matched_gt_idx (set), matched_pred_idx (set)
    """
    matched_gt = set()
    matched_pred = set()

    # build all candidate pairs
    pairs = []
    for pi, p in enumerate(pred_boxes):
        for gi, g in enumerate(gt_boxes):
            iou = iou_xyxy(p["box"], g["box"])
            if iou >= iou_thr:
                pairs.append((iou, pi, gi))

    # sort by iou desc, greedy match
    pairs.sort(reverse=True, key=lambda x: x[0])
    for iou, pi, gi in pairs:
        if pi in matched_pred or gi in matched_gt:
            continue
        matched_pred.add(pi)
        matched_gt.add(gi)

    return matched_gt, matched_pred


def guess_val_paths_from_data_yaml(data_yaml: Path):
    """
    尽量从 data.yaml 里解析出 val 路径（支持 val: xxx 或 val: [..] 简单情况）。
    解析不全就报错让你手动指定。
    """
    text = data_yaml.read_text(encoding="utf-8", errors="ignore").splitlines()
    val_line = None
    for line in text:
        if line.strip().startswith("val:"):
            val_line = line
            break
    if val_line is None:
        raise RuntimeError("在 data.yaml 里没找到 val: 字段，请手动在脚本里填 val_images_dir。")

    # val: path
    val_part = val_line.split("val:", 1)[1].strip().strip("'\"")
    # 很多数据集写的是 images/val
    val_path = Path(val_part)
    # 如果是相对路径，则相对 data.yaml 所在目录
    if not val_path.is_absolute():
        val_path = (data_yaml.parent / val_path).resolve()
    return val_path


def main(
    model_path: str,
    data_yaml: str = None,
    val_images_dir: str = None,
    val_labels_dir: str = None,
    conf: float = 0.25,
    iou_match: float = 0.5,
    max_images: int = 0,  # 0=全部
    copy_images: bool = True,
):
    model_path = str(model_path)
    model = YOLO(model_path)

    if val_images_dir is None:
        if data_yaml is None:
            raise RuntimeError("请提供 data_yaml 或者 val_images_dir。")
        val_images_dir = str(guess_val_paths_from_data_yaml(Path(data_yaml)))

    val_images_dir = Path(val_images_dir)
    if not val_images_dir.exists():
        raise RuntimeError(f"val_images_dir 不存在: {val_images_dir}")

    # labels dir：默认把 images/val -> labels/val
    if val_labels_dir is None:
        # 常见结构：.../images/val  对应  .../labels/val
        p = str(val_images_dir)
        if "images" in val_images_dir.parts:
            parts = list(val_images_dir.parts)
            parts[parts.index("images")] = "labels"
            val_labels_dir = Path(*parts)
        else:
            # 兜底：同级 labels/val
            val_labels_dir = val_images_dir.parent.parent / "labels" / val_images_dir.name
    else:
        val_labels_dir = Path(val_labels_dir)

    if not val_labels_dir.exists():
        print(f"[WARN] val_labels_dir 不存在: {val_labels_dir} (若你的标签不在这里，请手动指定 val_labels_dir)")
    else:
        print(f"[INFO] val_labels_dir: {val_labels_dir}")

    out_root = Path("analysis_results")
    out_root.mkdir(exist_ok=True)

    fn_dir = out_root / "FN_images"
    fp_dir = out_root / "FP_images"
    if copy_images:
        fn_dir.mkdir(exist_ok=True)
        fp_dir.mkdir(exist_ok=True)

    # 收集图片
    imgs = []
    for ext in IMG_EXTS:
        imgs.extend(val_images_dir.rglob(f"*{ext}"))
    imgs = sorted(imgs)
    if max_images and max_images > 0:
        imgs = imgs[:max_images]

    print(f"[INFO] Found {len(imgs)} val images.")

    false_neg_list = []
    false_pos_list = []
    summary_rows = []

    for idx, img_path in enumerate(imgs, 1):
        # 读图拿尺寸
        im = cv2.imdecode(np.fromfile(str(img_path), dtype=np.uint8), cv2.IMREAD_COLOR)
        if im is None:
            print(f"[WARN] 读图失败: {img_path}")
            continue
        h, w = im.shape[:2]

        # GT
        label_path = val_labels_dir / (img_path.stem + ".txt")
        gt_raw = load_gt_yolo_label(label_path)
        gt_boxes = []
        for cls, xywhn in gt_raw:
            box = yolo_xywhn_to_xyxy_abs(xywhn, w, h)
            gt_boxes.append({"cls": cls, "box": box})

        # Pred
        # 注意：你是 single_cls=True 的训练，这里我们也不按类别匹配，只按 IoU 匹配
        results = model.predict(
            source=str(img_path),
            conf=conf,
            iou=0.7,          # 这是NMS的iou阈值（跟匹配用的 iou_match 不同）
            verbose=False
        )
        r = results[0]
        pred_boxes = []
        if r.boxes is not None and len(r.boxes) > 0:
            xyxy = r.boxes.xyxy.cpu().numpy()
            confs = r.boxes.conf.cpu().numpy()
            for b, c in zip(xyxy, confs):
                pred_boxes.append({"box": b.astype(np.float32), "conf": float(c)})

        matched_gt, matched_pred = match_preds_to_gts(pred_boxes, gt_boxes, iou_thr=iou_match)

        tp = len(matched_gt)
        fn = len(gt_boxes) - tp
        fp = len(pred_boxes) - len(matched_pred)

        summary_rows.append([str(img_path), len(gt_boxes), len(pred_boxes), tp, fp, fn])

        if fn > 0:
            false_neg_list.append((str(img_path), fn))
            if copy_images:
                shutil.copy2(img_path, fn_dir / img_path.name)

        if fp > 0:
            false_pos_list.append((str(img_path), fp))
            if copy_images:
                shutil.copy2(img_path, fp_dir / img_path.name)

        if idx % 50 == 0 or idx == len(imgs):
            print(f"[PROGRESS] {idx}/{len(imgs)}")

    # 写结果
    (out_root / "false_negatives.txt").write_text(
        "\n".join([f"{p}\tFN={n}" for p, n in sorted(false_neg_list, key=lambda x: -x[1])]),
        encoding="utf-8"
    )
    (out_root / "false_positives.txt").write_text(
        "\n".join([f"{p}\tFP={n}" for p, n in sorted(false_pos_list, key=lambda x: -x[1])]),
        encoding="utf-8"
    )

    with open(out_root / "summary.csv", "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["image_path", "gt_count", "pred_count", "TP", "FP", "FN"])
        writer.writerows(summary_rows)

    print("\n[DONE]")
    print(f"  -> {out_root/'false_negatives.txt'}")
    print(f"  -> {out_root/'false_positives.txt'}")
    print(f"  -> {out_root/'summary.csv'}")
    if copy_images:
        print(f"  -> {fn_dir} (漏检图片)")
        print(f"  -> {fp_dir} (误检图片)")


if __name__ == "__main__":
    # ===== 你只需要改这里 =====
    # 1) best.pt 路径
    MODEL_PATH = r"runs\train\yolov11-011\weights\best.pt"

    # 2) 二选一：填 data.yaml 或者手动填 val_images_dir
    DATA_YAML = r"D:\ultralytics-main\shujuzengqiang\data.yaml"

    # 如果你不想从 data.yaml 自动解析 val 路径，就把下面两个路径填上，并把 DATA_YAML=None
    VAL_IMAGES_DIR = r"D:\ultralytics-main\shujuzengqiang\images\val"
    VAL_LABELS_DIR =r"D:\ultralytics-main\shujuzengqiang\labels\val"

    main(
        model_path=MODEL_PATH,
        data_yaml=DATA_YAML,
        val_images_dir=VAL_IMAGES_DIR,
        val_labels_dir=VAL_LABELS_DIR,
        conf=0.25,       # 推理置信度阈值（调低会减少漏检，但可能增加误检）
        iou_match=0.5,   # 判断“算检到”的匹配IoU阈值
        max_images=0,    # 0=全量；想先试跑可以填 200
        copy_images=True # True 会把 FN/FP 图片复制到文件夹
    )