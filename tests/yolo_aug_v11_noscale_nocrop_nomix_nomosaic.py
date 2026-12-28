import os 
import cv2
import random
import argparse
import numpy as np
from tqdm import tqdm

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# -----------------------------
# YOLO label IO
# -----------------------------
def load_labels_yolo(label_path):
    """加载YOLO标签文件"""
    labels = []
    if not os.path.exists(label_path):
        return labels
    with open(label_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line: continue
            parts = line.split()
            if len(parts) != 5: continue
            cls = int(float(parts[0]))
            x, y, w, h = map(float, parts[1:])
            labels.append([cls, x, y, w, h])
    return labels

def save_labels_yolo(labels, label_path):
    """保存YOLO标签文件"""
    os.makedirs(os.path.dirname(label_path), exist_ok=True)
    with open(label_path, 'w', encoding='utf-8') as f:
        for cls, x, y, w, h in labels:
            f.write(f"{int(cls)} {x:.6f} {y:.6f} {w:.6f} {h:.6f}\n")

# -----------------------------
# File helpers
# -----------------------------
def is_image_file(fn):
    return os.path.splitext(fn.lower())[1] in IMG_EXTS

def ensure_dir(p):
    os.makedirs(p, exist_ok=True)

def make_out_names(stem, idx, tag, ext=".jpg"):
    """生成带序号和标签的文件名"""
    base = f"{stem}__aug{idx:05d}__{tag}"
    return base + ext, base + ".txt"

# -----------------------------
# Optimized Albumentations transform
# -----------------------------
def build_optimized_transform():
    """
    根据用户参数优化的变换流程：
    - 无缩放，无裁剪
    - 弱化颜色变换与遮挡
    - 严格限制几何畸变
    """
    import albumentations as A

    return A.Compose(
        [
            # 1. 翻转变换
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.0), # 按要求设为 0.0

            # 2. 轻微平移与旋转 (不缩放)
            A.ShiftScaleRotate(
                shift_limit=0.04,      # 按要求: 0.04
                scale_limit=0.0,       # 禁止缩放
                rotate_limit=12,       # 按要求: 12
                border_mode=cv2.BORDER_REFLECT_101,
                p=0.60
            ),

            # 3. 仿射变换 (限定范围)
            A.Affine(
                scale=1.0,                         # 固定不缩放
                translate_percent=(0.0, 0.04),     # 按要求: ≤ 0.04
                rotate=(-8, 8),                    # 按要求: ±8
                shear=(-4, 4),                     # 按要求: ±4
                mode=cv2.BORDER_REFLECT_101,
                p=0.20                             # 按要求: 0.20
            ),

            # 4. 颜色变换 (幅度略降)
            A.ColorJitter(
                brightness=0.15, 
                contrast=0.15, 
                saturation=0.15, 
                hue=0.03, 
                p=0.50
            ),
            A.RandomBrightnessContrast(brightness_limit=0.15, contrast_limit=0.15, p=0.30),

            # 5. 遮挡 / Cutout (小块 + 低概率)
            A.CoarseDropout(
                num_holes_range=(1, 3),            # 减少空洞数量
                hole_height_range=(8, 32),         # 减小空洞尺寸
                hole_width_range=(8, 32), 
                fill=0,
                p=0.25                             # 低概率: 0.25
            ),
        ],
        bbox_params=A.BboxParams(
            format="yolo",
            label_fields=["class_ids"],
            min_visibility=0.35                    # 按要求: 0.35
        )
    )

# -----------------------------
# Main Process
# -----------------------------
def augment_dataset(input_image_dir, input_label_dir, output_image_dir, output_label_dir, per_image=5, seed=42):
    random.seed(seed)
    np.random.seed(seed)

    ensure_dir(output_image_dir)
    ensure_dir(output_label_dir)

    try:
        import albumentations as A
    except ImportError:
        raise RuntimeError("请安装依赖: pip install albumentations")

    transform = build_optimized_transform()
    all_files = [f for f in os.listdir(input_image_dir) if is_image_file(f)]
    all_files.sort()

    if not all_files:
        print("未找到图片文件。")
        return

    global_idx = 1
    for filename in tqdm(all_files, desc="Processing Augmentation"):
        img_path = os.path.join(input_image_dir, filename)
        stem = os.path.splitext(filename)[0]
        lbl_path = os.path.join(input_label_dir, stem + ".txt")

        image = cv2.imread(img_path)
        if image is None: continue
        
        labels = load_labels_yolo(lbl_path)
        if not labels: continue

        class_ids = [l[0] for l in labels]
        bboxes = [l[1:] for l in labels]

        for _ in range(per_image):
            try:
                out = transform(image=image, bboxes=bboxes, class_ids=class_ids)
                aug_img = out["image"]
                aug_bboxes = out["bboxes"]
                aug_cls = out["class_ids"]

                if len(aug_bboxes) == 0: continue

                out_img_name, out_lbl_name = make_out_names(stem, global_idx, "refined")
                global_idx += 1

                cv2.imwrite(os.path.join(output_image_dir, out_img_name), aug_img)
                
                aug_labels = [[int(c), *b] for c, b in zip(aug_cls, aug_bboxes)]
                save_labels_yolo(aug_labels, os.path.join(output_label_dir, out_lbl_name))
            except Exception as e:
                continue

    print(f"\n✅ 增强完成! \n总生成图片数: {global_idx - 1}")

def parse_args():
    parser = argparse.ArgumentParser(description="YOLO 数据增强工具 (优化参数版)")
    # 这里保持变量名不变，方便代码逻辑调用
    parser.add_argument("--input_image_dir", type=str, default=r"C:\Users\Administrator\Desktop\1\7")
    parser.add_argument("--input_label_dir", type=str, default=r"C:\Users\Administrator\Desktop\1\8")
    parser.add_argument("--output_image_dir", type=str, default=r"C:\Users\Administrator\Desktop\1\shu7")
    parser.add_argument("--output_label_dir", type=str, default=r"C:\Users\Administrator\Desktop\1\shu8")
    parser.add_argument("--per_image", type=int, default=5, help="每张图增强数量")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    augment_dataset(
        args.input_image_dir, args.input_label_dir,
        args.output_image_dir, args.output_label_dir,
        args.per_image, args.seed
    )