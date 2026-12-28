import math
import os
import random
import shutil

import cv2
import numpy as np

# =========================================================
# 增强概率配置
# =========================================================

AUG_PROB = {
    "rotate": 0.3,
    "brightness": 0.8,
    "noise": 0.6,
    "flip": 0.7,
    "black_patch": 0.4,
    "blur": 0.3,
    "motion_blur": 0.2,
    "scale": 0.5,
}

# =========================================================
# 亮度增强（增强幅度更大）
# =========================================================


def adjust_brightness(image):

    alpha = random.uniform(0.6, 1.6)  # 对比度/亮度倍率
    beta = random.randint(-40, 40)  # 亮度偏移

    return cv2.convertScaleAbs(image, alpha=alpha, beta=beta)


# =========================================================
# 噪声
# =========================================================


def add_gaussian_noise(image, mean=0, std=15):

    noise = np.random.normal(mean, std, image.shape).astype(np.float32)

    noisy = image.astype(np.float32) + noise

    return np.clip(noisy, 0, 255).astype(np.uint8)


# =========================================================
# 高斯模糊
# =========================================================


def gaussian_blur(image):

    k = random.choice([3, 5])

    return cv2.GaussianBlur(image, (k, k), 0)


# =========================================================
# 运动模糊
# =========================================================


def motion_blur(image, degree=10, angle=45):

    image = np.array(image)

    M = cv2.getRotationMatrix2D((degree / 2, degree / 2), angle, 1)

    kernel = np.diag(np.ones(degree))

    kernel = cv2.warpAffine(kernel, M, (degree, degree))

    kernel = kernel / degree

    blurred = cv2.filter2D(image, -1, kernel)

    return blurred


# =========================================================
# 随机缩放
# =========================================================


def random_scale(image):

    scale = random.uniform(0.8, 1.2)

    h, w = image.shape[:2]

    new_w = int(w * scale)
    new_h = int(h * scale)

    scaled = cv2.resize(image, (new_w, new_h))

    scaled = cv2.resize(scaled, (w, h))

    return scaled


# =========================================================
# 黑色遮挡
# =========================================================


def add_single_black_patch(image, min_size=100, max_size=300):

    h, w = image.shape[:2]

    size = random.randint(min_size, min(max_size, h, w))

    x = random.randint(0, w - size)
    y = random.randint(0, h - size)

    image[y : y + size, x : x + size] = 0

    return image


# =========================================================
# YOLO 标签读取
# =========================================================


def read_yolo_label(label_path):

    boxes = []

    if not os.path.exists(label_path):
        return boxes

    with open(label_path) as f:
        for line in f:
            parts = line.strip().split()

            if len(parts) == 5:
                cls, cx, cy, w, h = map(float, parts)

                boxes.append([cls, cx, cy, w, h])

    return boxes


# =========================================================
# YOLO 标签保存
# =========================================================


def save_yolo_label(save_path, boxes):

    with open(save_path, "w") as f:
        for box in boxes:
            cls = int(box[0])

            cx = max(0.0, min(1.0, box[1]))
            cy = max(0.0, min(1.0, box[2]))
            bw = max(0.0, min(1.0, box[3]))
            bh = max(0.0, min(1.0, box[4]))

            f.write(f"{cls} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}\n")


# =========================================================
# 翻转 bbox
# =========================================================


def flip_boxes(boxes):

    new_boxes = []

    for cls, cx, cy, w, h in boxes:
        cx = 1.0 - cx

        new_boxes.append([cls, cx, cy, w, h])

    return new_boxes


# =========================================================
# 旋转图像 + bbox
# =========================================================


def rotate_image_and_boxes(image, boxes, angle):

    h, w = image.shape[:2]

    cx_img, cy_img = w / 2.0, h / 2.0

    M = cv2.getRotationMatrix2D((cx_img, cy_img), angle, 1.0)

    rotated_img = cv2.warpAffine(image, M, (w, h))

    rad = -math.radians(angle)

    new_boxes = []

    for cls, cx, cy, bw, bh in boxes:
        x = cx * w
        y = cy * h

        x0, y0 = x - cx_img, y - cy_img

        x1 = x0 * math.cos(rad) - y0 * math.sin(rad) + cx_img
        y1 = x0 * math.sin(rad) + y0 * math.cos(rad) + cy_img

        cx_new = x1 / w
        cy_new = y1 / h

        if 0 <= cx_new <= 1 and 0 <= cy_new <= 1:
            new_boxes.append([cls, cx_new, cy_new, bw, bh])

    return rotated_img, new_boxes


# =========================================================
# 数据增强流程
# =========================================================


def augment(image, boxes):

    aug_img = image.copy()
    aug_boxes = [box[:] for box in boxes]

    if random.random() < AUG_PROB["rotate"]:
        angle = random.uniform(-45, 45)

        aug_img, aug_boxes = rotate_image_and_boxes(aug_img, aug_boxes, angle)

    if random.random() < AUG_PROB["brightness"]:
        aug_img = adjust_brightness(aug_img)

    if random.random() < AUG_PROB["noise"]:
        aug_img = add_gaussian_noise(aug_img)

    if random.random() < AUG_PROB["blur"]:
        aug_img = gaussian_blur(aug_img)

    if random.random() < AUG_PROB["motion_blur"]:
        aug_img = motion_blur(aug_img)

    if random.random() < AUG_PROB["scale"]:
        aug_img = random_scale(aug_img)

    if random.random() < AUG_PROB["flip"]:
        aug_img = cv2.flip(aug_img, 1)

        aug_boxes = flip_boxes(aug_boxes)

    if random.random() < AUG_PROB["black_patch"]:
        aug_img = add_single_black_patch(aug_img)

    return aug_img, aug_boxes


# =========================================================
# 批量增强
# =========================================================


def batch_augment(img_dir, label_dir, out_img_dir, out_label_dir, skip_aug_files=True):

    os.makedirs(out_img_dir, exist_ok=True)
    os.makedirs(out_label_dir, exist_ok=True)

    src_classes = os.path.join(label_dir, "classes.txt")

    if os.path.exists(src_classes):
        shutil.copy(src_classes, os.path.join(out_label_dir, "classes.txt"))

        print("classes.txt 已复制")

    img_list = [f for f in os.listdir(img_dir) if f.lower().endswith((".jpg", ".png", ".jpeg"))]

    print(f"[INFO] total input images: {len(img_list)}")
    processed = 0
    skipped_aug = 0
    skipped_no_label = 0
    skipped_bad_image = 0

    for img_name in img_list:
        if skip_aug_files and "_aug" in os.path.splitext(img_name)[0]:
            skipped_aug += 1
            continue

        img_path = os.path.join(img_dir, img_name)

        label_path = os.path.join(label_dir, os.path.splitext(img_name)[0] + ".txt")

        if not os.path.exists(label_path):
            skipped_no_label += 1
            continue

        image = cv2.imread(img_path)

        if image is None:
            skipped_bad_image += 1
            continue

        boxes = read_yolo_label(label_path)

        aug_img, aug_boxes = augment(image, boxes)

        base = os.path.splitext(img_name)[0]

        new_img_name = base + "_aug.jpg"
        new_label_name = base + "_aug.txt"

        cv2.imwrite(os.path.join(out_img_dir, new_img_name), aug_img)

        save_yolo_label(os.path.join(out_label_dir, new_label_name), aug_boxes)

        processed += 1
        print("Augmented:", new_img_name)

    print(
        f"[DONE] processed={processed}, skipped_aug={skipped_aug}, "
        f"skipped_no_label={skipped_no_label}, skipped_bad_image={skipped_bad_image}"
    )


# =========================================================
# 主程序


if __name__ == "__main__":
    batch_augment(
        img_dir=r"C:\Users\Administrator\Desktop\2\1",
        label_dir=r"C:\Users\Administrator\Desktop\2\2",
        out_img_dir=r"C:\Users\Administrator\Desktop\2\3",
        out_label_dir=r"C:\Users\Administrator\Desktop\2\4",
        skip_aug_files=False,
    )
