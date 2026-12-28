from pathlib import Path

# 图片和标签目录（自己改）
images_dir = Path(r"D:\ultralytics-main\shujuzengqiang\images\val")
labels_dir = Path(r"D:\ultralytics-main\shujuzengqiang\labels\val")

# 支持的图片格式
img_exts = [".jpg", ".jpeg", ".png", ".bmp", ".webp"]

# 收集所有图片名（不带后缀）
image_names = set()

for ext in img_exts:
    for img in images_dir.rglob(f"*{ext}"):
        image_names.add(img.stem)

# 找孤儿标签
orphan_labels = []

for txt in labels_dir.rglob("*.txt"):
    # 跳过 classes.txt
    if txt.name == "classes.txt":
        continue

    if txt.stem not in image_names:
        orphan_labels.append(txt)

print("发现孤儿标签数量:", len(orphan_labels))

# 删除
for txt in orphan_labels:
    print("删除:", txt)
    txt.unlink()

print("清理完成")
