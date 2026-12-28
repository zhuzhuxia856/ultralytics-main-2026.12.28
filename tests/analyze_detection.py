import csv
import os
import shutil
from pathlib import Path

import cv2

from ultralytics import YOLO

IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".webp")

model_path = r"runs/train/yolov11-011/weights/best.pt"
val_images = r"D:\ultralytics-main\shujuzengqiang\images\val"
val_labels = r"D:\ultralytics-main\shujuzengqiang\labels\val"

conf_thres = 0.25
iou_match = 0.5

model = YOLO(model_path)

# 输出目录
out_dir = Path("analysis_results")
fn_dir = out_dir / "FN_images"
fp_dir = out_dir / "FP_images"

out_dir.mkdir(exist_ok=True)
fn_dir.mkdir(exist_ok=True)
fp_dir.mkdir(exist_ok=True)


def iou(box1, box2):

    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    inter = max(0, x2 - x1) * max(0, y2 - y1)

    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])

    union = area1 + area2 - inter

    if union == 0:
        return 0

    return inter / union


def load_gt(label_path, w, h):

    gts = []

    if not os.path.exists(label_path):
        return gts

    with open(label_path) as f:
        lines = f.readlines()

    for l in lines:
        _cls, x, y, bw, bh = map(float, l.split())

        x1 = (x - bw / 2) * w
        y1 = (y - bh / 2) * h
        x2 = (x + bw / 2) * w
        y2 = (y + bh / 2) * h

        gts.append([x1, y1, x2, y2])

    return gts


TP = 0
FP = 0
FN = 0

images = list(Path(val_images).rglob("*"))
images = [i for i in images if i.suffix.lower() in IMG_EXTS]

print("total images:", len(images))

summary = []

false_neg = []
false_pos = []

for img in images:
    im = cv2.imread(str(img))
    h, w = im.shape[:2]

    label = Path(val_labels) / (img.stem + ".txt")
    gts = load_gt(label, w, h)

    res = model.predict(str(img), conf=conf_thres, verbose=False)[0]

    preds = []

    if res.boxes is not None:
        preds = res.boxes.xyxy.cpu().numpy()

    matched_gt = set()
    matched_pred = set()

    for pi, p in enumerate(preds):
        for gi, g in enumerate(gts):
            if gi in matched_gt:
                continue

            if iou(p, g) >= iou_match:
                matched_gt.add(gi)
                matched_pred.add(pi)
                break

    tp = len(matched_gt)
    fp = len(preds) - len(matched_pred)
    fn = len(gts) - len(matched_gt)

    TP += tp
    FP += fp
    FN += fn

    summary.append([str(img), len(gts), len(preds), tp, fp, fn])

    if fn > 0:
        false_neg.append((img.name, fn))
        shutil.copy2(img, fn_dir / img.name)

    if fp > 0:
        false_pos.append((img.name, fp))
        shutil.copy2(img, fp_dir / img.name)


print("\n========= RESULT =========")

print("TP:", TP)
print("FP:", FP)
print("FN:", FN)

precision = TP / (TP + FP) if TP + FP > 0 else 0
recall = TP / (TP + FN) if TP + FN > 0 else 0
f1 = 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0

print("Precision:", round(precision, 4))
print("Recall:", round(recall, 4))
print("F1:", round(f1, 4))


# 保存CSV
csv_path = out_dir / "summary.csv"

with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
    writer = csv.writer(f)
    writer.writerow(["image_path", "gt_count", "pred_count", "TP", "FP", "FN"])
    writer.writerows(summary)


# 输出误检列表
fn_txt = out_dir / "false_negatives.txt"
fp_txt = out_dir / "false_positives.txt"

with open(fn_txt, "w", encoding="utf-8") as f:
    f.writelines(f"{name}\tFN={n}\n" for name, n in sorted(false_neg, key=lambda x: -x[1]))


with open(fp_txt, "w", encoding="utf-8") as f:
    f.writelines(f"{name}\tFP={n}\n" for name, n in sorted(false_pos, key=lambda x: -x[1]))


print("\n[DONE]")
print("漏检图片:", len(false_neg))
print("误检图片:", len(false_pos))

print("FN list:", fn_txt)
print("FP list:", fp_txt)
print("CSV:", csv_path)

print("漏检图片文件夹:", fn_dir)
print("误检图片文件夹:", fp_dir)
