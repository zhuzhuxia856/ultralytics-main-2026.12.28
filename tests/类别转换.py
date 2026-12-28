import os

# ===== 修改这里 =====
label_folder = r"C:\Users\Administrator\Desktop\dates\valid\labels"   # 你的txt标签文件夹
# ===================

def polygon_to_bbox(coords):
    xs = coords[0::2]
    ys = coords[1::2]

    x_min = min(xs)
    x_max = max(xs)
    y_min = min(ys)
    y_max = max(ys)

    x_center = (x_min + x_max) / 2
    y_center = (y_min + y_max) / 2
    width = x_max - x_min
    height = y_max - y_min

    return x_center, y_center, width, height


for file in os.listdir(label_folder):

    if not file.endswith(".txt"):
        continue

    path = os.path.join(label_folder, file)

    new_lines = []

    with open(path, "r") as f:
        lines = f.readlines()

    for line in lines:

        parts = line.strip().split()

        if len(parts) < 5:
            continue

        class_id = int(parts[0]) + 1   # 类别+1
        coords = list(map(float, parts[1:]))

        # 如果是polygon格式
        if len(coords) > 4:

            x_center, y_center, w, h = polygon_to_bbox(coords)

        else:
            # 如果已经是bbox
            x_center = coords[0]
            y_center = coords[1]
            w = coords[2]
            h = coords[3]

        new_line = f"{class_id} {x_center} {y_center} {w} {h}\n"
        new_lines.append(new_line)

    with open(path, "w") as f:
        f.writelines(new_lines)

print("转换完成！所有标签已变为 YOLO检测格式，并且类别+1")