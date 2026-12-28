import os
from pathlib import Path

import cv2

from ultralytics import YOLO

# ============ 配置区 ============
MODEL_PATH = "output/runs/dianlan-zong/weights/best.pt"  # 模型路径
VIDEO_PATH = r"D:\\ultralytics-main\\ (2).mp4"  # 视频路径
SAVE_OUTPUT = True  # 是否保存检测结果
SHOW_WINDOW = True  # 是否显示窗口
OUTPUT_DIR = "runs/detect/video_predict"  # 输出目录


# ============ 路径检查 ============
def check_files():
    """检查模型和视频文件是否存在."""
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"❌ 模型文件不存在: {MODEL_PATH}")
    if not os.path.exists(VIDEO_PATH):
        raise FileNotFoundError(f"❌ 视频文件不存在: {VIDEO_PATH}")
    print(f"✅ 模型加载成功: {MODEL_PATH}")
    print(f"✅ 视频加载成功: {VIDEO_PATH}")


# ============ 主程序 ============
def main():
    # 1. 检查文件
    check_files()

    # 2. 加载模型
    model = YOLO(MODEL_PATH)
    print(f"📊 使用设备: {model.device}")

    # 3. 打开视频
    cap = cv2.VideoCapture(VIDEO_PATH)
    if not cap.isOpened():
        raise ValueError("❌ 无法打开视频文件")

    # 4. 获取视频原始属性
    original_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    original_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    print("📹 视频信息:")
    print(f"   - 分辨率: {original_width}x{original_height}")
    print(f"   - 帧率: {fps} FPS")
    print(f"   - 总帧数: {total_frames}")

    # 5. 设置输出视频（如果需要保存）
    out = None
    if SAVE_OUTPUT:
        Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)
        output_path = os.path.join(OUTPUT_DIR, f"detected_{Path(VIDEO_PATH).name}")
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        out = cv2.VideoWriter(output_path, fourcc, fps, (original_width, original_height))
        print(f"💾 输出路径: {output_path}")

    # 6. 逐帧处理
    frame_count = 0
    print("\n🚀 开始检测...")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_count += 1

        # YOLOv11 推理（不改变尺寸）
        results = model.predict(frame, verbose=False)

        # 绘制检测框（在原始尺寸上）
        annotated_frame = results[0].plot()

        # 显示进度和FPS
        if frame_count % 30 == 0:
            progress = (frame_count / total_frames) * 100
            print(f"⏳ 进度: {frame_count}/{total_frames} ({progress:.1f}%)")

        # 在画面上显示帧数
        cv2.putText(
            annotated_frame,
            f"Frame: {frame_count}/{total_frames}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2,
        )

        # 保存视频
        if SAVE_OUTPUT and out is not None:
            out.write(annotated_frame)

        # 显示窗口（保持原尺寸）
        if SHOW_WINDOW:
            cv2.imshow("YOLOv11 Detection (Original Size)", annotated_frame)
            key = cv2.waitKey(1) & 0xFF
            if key == 27:  # ESC 退出
                print("⚠️ 用户中断检测")
                break
            elif key == ord("p"):  # P 暂停/继续
                cv2.waitKey(0)

    # 7. 释放资源
    cap.release()
    if out is not None:
        out.release()
    cv2.destroyAllWindows()

    print(f"\n✅ 检测完成! 共处理 {frame_count} 帧")
    if SAVE_OUTPUT:
        print(f"💾 结果已保存至: {output_path}")


# ============ 运行 ============
if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"❌ 错误: {e}")
