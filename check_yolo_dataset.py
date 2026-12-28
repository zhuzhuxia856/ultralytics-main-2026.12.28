# check_yolo_dataset.py
import argparse
import sys
from pathlib import Path

try:
    import yaml
except Exception:
    print("请先安装 pyyaml：pip install pyyaml")
    sys.exit(1)


def load_yaml(path):
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def find_images_from_path(p):
    p = Path(p)
    if p.is_file() and p.suffix == ".txt":
        # 文件列出图片路径
        imgs = [Path(line.strip()) for line in open(p, encoding="utf-8") if line.strip()]
        imgs = [i for i in imgs if i.suffix.lower() in IMG_EXTS]
        return imgs
    elif p.is_dir():
        imgs = []
        for ext in IMG_EXTS:
            imgs += list(p.rglob(f"*{ext}"))
        return imgs
    else:
        # if it's a glob-like string
        from glob import glob as g

        matches = g(str(p))
        return [Path(x) for x in matches if Path(x).suffix.lower() in IMG_EXTS]


def candidate_label_paths(img_path):
    img = Path(img_path)
    candidates = []
    # same folder, .txt
    candidates.append(img.with_suffix(".txt"))
    # parent 'labels' sibling
    if "images" in [p.name.lower() for p in img.parts]:
        parts = list(img.parts)
        for i, name in enumerate(parts):
            if name.lower() == "images":
                parts2 = parts.copy()
                parts2[i] = "labels"
                lab = Path(*parts2).with_suffix(".txt")
                candidates.append(lab)
    # sibling dir labels under parent
    candidates.append(img.parent.parent / "labels" / img.name.replace(img.suffix, ".txt"))
    # labels in same parent folder
    candidates.append(img.parent / "labels" / img.with_suffix(".txt").name)
    # absolute fallback
    return [p for p in candidates if p is not None]


def check_label_file(p, nc=None):
    problems = []
    if not p.exists():
        return ["MISSING"]
    lines = [l.strip() for l in open(p, encoding="utf-8") if l.strip()]
    if len(lines) == 0:
        return ["EMPTY"]
    for i, l in enumerate(lines, 1):
        parts = l.split()
        if len(parts) < 5:
            problems.append(f"LINE_FMT:{i}")
            continue
        try:
            cls = int(float(parts[0]))
            coords = list(map(float, parts[1:5]))
        except Exception:
            problems.append(f"LINE_PARSE:{i}")
            continue
        if nc is not None and (cls < 0 or cls >= nc):
            problems.append(f"CLASS_OOB:{i} (class={cls})")
        x, y, w, h = coords
        if w <= 0 or h <= 0:
            problems.append(f"WH_NONPOS:{i} (w={w},h={h})")
        if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
            problems.append(f"XY_OOB:{i} (x={x},y={y})")
        if not (0.0 < w <= 1.0 and 0.0 < h <= 1.0):
            problems.append(f"WH_OOB:{i} (w={w},h={h})")
        # check bbox inside image when possible is omitted here (no img read)
    return problems


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, help="path to data.yaml")
    args = parser.parse_args()

    data = load_yaml(args.data)
    if not isinstance(data, dict):
        print("data.yaml 解析失败，内容非 dict")
        return
    for key in ("train", "val"):
        if key not in data:
            print(f"ERROR: data.yaml 缺少 '{key}:' 键 (必须包含 train 和 val).")
            return
    nc = data.get("nc", None)
    names = data.get("names", None)
    print("Loaded data.yaml:")
    print(" train:", data["train"])
    print(" val:  ", data["val"])
    print(" nc:", nc)
    if names:
        print(" names:", names)

    # collect images
    imgs_train = find_images_from_path(data["train"])
    imgs_val = find_images_from_path(data["val"])
    print(f"Found {len(imgs_train)} train images, {len(imgs_val)} val images")

    def examine(imgs, split):
        missing_label = []
        empty_label = []
        bad_files = {}
        used_classes = set()
        checked = 0
        for img in imgs:
            checked += 1
            labs = candidate_label_paths(img)
            lab = None
            for c in labs:
                if c.exists():
                    lab = c
                    break
            if lab is None:
                missing_label.append(img)
                continue
            res = check_label_file(lab, nc)
            if res == ["EMPTY"]:
                empty_label.append(lab)
            elif res == ["MISSING"]:
                missing_label.append(img)
            elif res:
                bad_files[str(lab)] = res
            else:
                # collect classes quickly
                for l in open(lab, encoding="utf-8"):
                    if l.strip():
                        cls = int(float(l.split()[0]))
                        used_classes.add(cls)
        print(f"\n--- {split} summary ---")
        print("checked images:", checked)
        print("missing label files:", len(missing_label))
        print("empty label files:", len(empty_label))
        print("bad label files:", len(bad_files))
        if len(missing_label) > 0:
            print("示例缺失 label:", missing_label[:5])
        if len(empty_label) > 0:
            print("示例空 label:", empty_label[:5])
        if len(bad_files) > 0:
            print("示例错误 label (path -> problems):")
            for k, v in list(bad_files.items())[:6]:
                print(" ", k, "->", v)
        print("classes used in this split:", sorted(used_classes)[:20])

    examine(imgs_train, "train")
    examine(imgs_val, "val")
    print(
        "\n检查完成。常见修复：\n - 修正 data.yaml 路径/键\n - 将像素 bbox / 整数归一化到 [0,1]\n - 将 class id 调整为从 0 开始且不超过 nc-1\n - 确保每张训练图片都有对应的 .txt（或在 data.yaml 中仅列入有标注的图片）"
    )


if __name__ == "__main__":
    main()
