from pathlib import Path

LABEL_DIR = Path(r"C:\Users\Administrator\Desktop\1\4")  # ←改成你的labels目录（包含txt）
changed_files = 0
bad_lines = 0

for txt in LABEL_DIR.rglob("*.txt"):
    lines = txt.read_text(encoding="utf-8", errors="ignore").splitlines()
    out = []
    changed = False

    for line in lines:
        line = line.strip()
        if not line:
            continue
        parts = line.split()

        # YOLO一行至少5列：class x y w h
        if len(parts) < 5:
            bad_lines += 1
            changed = True
            continue

        # 强制单类：class_id = 0
        if parts[0] != "0":
            parts[0] = "0"
            changed = True

        # 只保留前5列，避免后面多余字段导致别的软件出问题
        out.append(" ".join(parts[:5]))

    if changed:
        txt.write_text("\n".join(out) + ("\n" if out else ""), encoding="utf-8")
        changed_files += 1

print("done")
print("changed_files =", changed_files)
print("bad_lines_removed =", bad_lines)
