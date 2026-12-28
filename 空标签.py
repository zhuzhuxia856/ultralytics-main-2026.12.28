from pathlib import Path
import csv

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}

def collect_image_stems(images_dir: Path):
    imgs = []
    for p in images_dir.rglob("*"):
        if p.is_file() and p.suffix.lower() in IMG_EXTS:
            imgs.append(p)
    stem_map = {}
    dup = {}
    for p in imgs:
        s = p.stem
        if s in stem_map:
            dup.setdefault(s, []).append(p)
            dup[s].append(stem_map[s])
        else:
            stem_map[s] = p
    # 去重 dup 列表
    for k in list(dup.keys()):
        dup[k] = sorted(set(dup[k]), key=lambda x: str(x))
    return stem_map, dup

def collect_label_stems(labels_dir: Path):
    txts = sorted([p for p in labels_dir.rglob("*.txt") if p.is_file()])
    stem_map = {}
    dup = {}
    for p in txts:
        s = p.stem
        if s in stem_map:
            dup.setdefault(s, []).append(p)
            dup[s].append(stem_map[s])
        else:
            stem_map[s] = p
    for k in list(dup.keys()):
        dup[k] = sorted(set(dup[k]), key=lambda x: str(x))
    return stem_map, dup

def check_label_file(txt_path: Path):
    """
    返回：status, detail
    status: OK / EMPTY / BAD_FORMAT
    """
    try:
        lines = txt_path.read_text(encoding="utf-8", errors="ignore").splitlines()
    except Exception as e:
        return "BAD_FORMAT", f"read_error: {e}"

    # 去掉空行
    lines = [ln.strip() for ln in lines if ln.strip()]
    if len(lines) == 0:
        return "EMPTY", "no content"

    # 简单校验：每行至少5列，且都是数字（class x y w h）
    for i, ln in enumerate(lines, 1):
        parts = ln.split()
        if len(parts) < 5:
            return "BAD_FORMAT", f"line {i}: less than 5 fields => {ln}"
        # 检查数字
        for j in range(5):
            try:
                float(parts[j])
            except:
                return "BAD_FORMAT", f"line {i}: field {j+1} not number => {ln}"
    return "OK", f"{len(lines)} objects"

def write_list(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(rows) + ("\n" if rows else ""), encoding="utf-8")

def write_csv(path: Path, header, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)

def main(images_dir: str, labels_dir: str, out_dir: str = "dataset_check_report"):
    images_dir = Path(images_dir)
    labels_dir = Path(labels_dir)
    out_dir = Path(out_dir)

    if not images_dir.exists():
        raise RuntimeError(f"images_dir 不存在: {images_dir}")
    if not labels_dir.exists():
        raise RuntimeError(f"labels_dir 不存在: {labels_dir}")

    img_map, img_dups = collect_image_stems(images_dir)
    lbl_map, lbl_dups = collect_label_stems(labels_dir)

    img_stems = set(img_map.keys())
    lbl_stems = set(lbl_map.keys())

    # 1) labels 多余：有txt但没图
    orphan_labels = sorted(lbl_stems - img_stems)
    orphan_label_paths = [str(lbl_map[s]) for s in orphan_labels]

    # 2) images 多余：有图但没txt
    missing_labels = sorted(img_stems - lbl_stems)
    missing_label_suggestions = []
    for s in missing_labels:
        missing_label_suggestions.append([str(img_map[s]), str(labels_dir / f"{s}.txt")])

    # 3) label 文件质量检查（空文件/格式坏）
    label_health_rows = []
    empty_labels = []
    bad_labels = []
    for s, txt in lbl_map.items():
        status, detail = check_label_file(txt)
        label_health_rows.append([s, str(txt), status, detail])
        if status == "EMPTY":
            empty_labels.append(str(txt))
        elif status == "BAD_FORMAT":
            bad_labels.append([s, str(txt), detail])

    # 4) 同名重复（通常不该发生，但如果发生会引发错配风险）
    dup_img_rows = []
    for stem, paths in img_dups.items():
        for p in paths:
            dup_img_rows.append([stem, str(p)])

    dup_lbl_rows = []
    for stem, paths in lbl_dups.items():
        for p in paths:
            dup_lbl_rows.append([stem, str(p)])

    # 输出
    out_dir.mkdir(exist_ok=True)

    write_list(out_dir / "orphan_labels.txt", orphan_label_paths)
    write_csv(out_dir / "missing_labels.csv",
              ["image_path", "suggested_label_path"],
              missing_label_suggestions)

    write_csv(out_dir / "label_health.csv",
              ["stem", "label_path", "status", "detail"],
              label_health_rows)

    write_list(out_dir / "empty_labels.txt", empty_labels)

    write_csv(out_dir / "bad_labels.csv",
              ["stem", "label_path", "detail"],
              bad_labels)

    write_csv(out_dir / "duplicate_image_stems.csv",
              ["stem", "image_path"],
              dup_img_rows)

    write_csv(out_dir / "duplicate_label_stems.csv",
              ["stem", "label_path"],
              dup_lbl_rows)

    # 控制台摘要
    print("[SUMMARY]")
    print("images_dir:", images_dir)
    print("labels_dir:", labels_dir)
    print("total_images:", len(img_map))
    print("total_labels:", len(lbl_map))
    print("orphan_labels (txt without image):", len(orphan_labels))
    print("missing_labels (image without txt):", len(missing_labels))
    print("empty_labels:", len(empty_labels))
    print("bad_labels:", len(bad_labels))
    print("duplicate_image_stems:", len(img_dups))
    print("duplicate_label_stems:", len(lbl_dups))
    print("\nReport saved to:", out_dir.resolve())

if __name__ == "__main__":
    # ====== 你只需要改这里 ======
    IMAGES_DIR = r"D:\ultralytics-main\shujuzengqiang\images\val"  # 或 images\val
    LABELS_DIR = r"D:\ultralytics-main\shujuzengqiang\labels\val"  # 或 labels\val

    main(IMAGES_DIR, LABELS_DIR)