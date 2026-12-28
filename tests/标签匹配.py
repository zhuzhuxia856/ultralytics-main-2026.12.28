import os

# ===============================
# 修改为你的数据集路径
# ===============================

image_dir = r"C:\Users\Administrator\Desktop\3\image"
label_dir = r"C:\Users\Administrator\Desktop\3\label"

# 支持的图片格式
img_formats = [".jpg", ".jpeg", ".png", ".bmp"]

# ===============================
# 读取图片和标签
# ===============================

images = set()
labels = set()

# 获取图片名（不含后缀）
for file in os.listdir(image_dir):
    name, ext = os.path.splitext(file)
    if ext.lower() in img_formats:
        images.add(name)

# 获取标签名（不含后缀）
for file in os.listdir(label_dir):
    name, ext = os.path.splitext(file)
    if ext.lower() == ".txt":
        labels.add(name)

# ===============================
# 找出不匹配文件
# ===============================

# 没有标签的图片
images_without_label = images - labels

# 没有图片的标签
labels_without_image = labels - images

# ===============================
# 删除没有标签的图片
# ===============================

deleted_images = 0

for name in images_without_label:
    for ext in img_formats:
        img_path = os.path.join(image_dir, name + ext)
        if os.path.exists(img_path):
            os.remove(img_path)
            deleted_images += 1
            print(f"删除图片: {img_path}")

# ===============================
# 删除没有图片的标签
# ===============================

deleted_labels = 0

for name in labels_without_image:
    label_path = os.path.join(label_dir, name + ".txt")
    if os.path.exists(label_path):
        os.remove(label_path)
        deleted_labels += 1
        print(f"删除标签: {label_path}")

# ===============================
# 输出结果
# ===============================

print("\n清理完成！")
print("删除图片数量:", deleted_images)
print("删除标签数量:", deleted_labels)
print("剩余匹配图片:", len(images) - len(images_without_label))
