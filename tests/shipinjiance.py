import os
import sys
import tkinter as tk
from pathlib import Path
from tkinter import filedialog

import cv2
import torch

from ultralytics import YOLO


def choose_input_source():
    print("请选择输入来源：")
    print("[1] 摄像头")
    print("[2] 视频文件")
    choice = input("请输入数字 (1 或 2): ").strip()

    if choice == "1":
        return 0, "摄像头"
    elif choice == "2":
        # 选择视频文件
        root = tk.Tk()
        root.withdraw()
        video_path = filedialog.askopenfilename(
            title="选择视频文件", filetypes=[("视频文件", "*.mp4;*.avi;*.mkv;*.mov"), ("所有文件", "*.*")]
        )
        if not video_path:
            print("未选择视频文件，程序退出")
            sys.exit(0)
        return video_path, video_path
    else:
        print("无效的输入，程序退出")
        sys.exit(1)


def resize_for_display(img, max_w=960, max_h=720, allow_upscale=False):
    """仅用于显示：等比缩放图像到不超过 (max_w, max_h) 的尺寸。 - allow_upscale=False 时，永不放大，只会缩小或原样显示。.
    """
    h, w = img.shape[:2]
    if not allow_upscale and w <= max_w and h <= max_h:
        return img, 1.0  # 不放大，原样显示
    scale = min(max_w / w, max_h / h)
    # 如果不允许放大，且scale>1，则强制为1
    if not allow_upscale and scale > 1:
        scale = 1.0
    new_w, new_h = int(w * scale), int(h * scale)
    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    resized = cv2.resize(img, (new_w, new_h), interpolation=interp)
    return resized, scale


def detect_media():
    # ======================= 配置区 =======================
    # 模型配置
    model_config = {
        "model_path": r"D:\ultralytics-main\output\runs\dianlan-zong\weights\best.pt",
        "download_url": "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt",
    }

    # 推理参数
    predict_config = {
        "conf_thres": 0.25,  # 置信度阈值
        "iou_thres": 0.45,  # IoU阈值
        "imgsz": 640,  # 输入分辨率
        "line_width": 2,  # 检测框线宽（作用于保存/原始帧；显示缩小后看起来更细）
        "device": "cuda:0" if torch.cuda.is_available() else "cpu",
    }

    # 显示参数（只影响窗口显示，不影响保存的视频分辨率）
    display_config = {
        "max_w": 960,  # 显示窗口的最大宽度
        "max_h": 720,  # 显示窗口的最大高度
        "allow_upscale": False,  # 不允许放大（核心开关）
    }
    # ====================== 配置结束 ======================

    try:
        # 选择输入来源
        input_source, source_desc = choose_input_source()

        # 初始化视频源
        cap = cv2.VideoCapture(input_source)
        if isinstance(input_source, int):
            # 摄像头时可按需设定采集分辨率（不影响显示缩放策略）
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 720)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        if not cap.isOpened():
            raise OSError(f"无法打开视频源 ({source_desc})，请检查设备连接或文件路径。")

        # 询问是否保存推理出的视频文件
        save_video = False
        video_writer = None
        output_path = None
        answer = input("是否保存推理出的视频文件？(y/n): ").strip().lower()
        if answer == "y":
            save_video = True
            save_dir = os.path.join(os.getcwd(), "predict")
            os.makedirs(save_dir, exist_ok=True)
            # 获取视频属性（用于保存原始分辨率）
            frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            fps = cap.get(cv2.CAP_PROP_FPS)
            if not fps or fps == 0:
                fps = 25
            output_path = os.path.join(save_dir, "output_inference.mp4")
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            video_writer = cv2.VideoWriter(output_path, fourcc, fps, (frame_width, frame_height))
            print(f"推理视频将保存至: {output_path}")

        # 加载模型（带异常捕获）
        if not Path(model_config["model_path"]).exists():
            if model_config["download_url"]:
                print("开始下载模型...")
                YOLO(model_config["download_url"]).download(model_config["model_path"])
            else:
                raise FileNotFoundError(f"模型文件不存在: {model_config['model_path']}")

        # 初始化模型
        model = YOLO(model_config["model_path"]).to(predict_config["device"])
        print(f"✅ 模型加载成功 | 设备: {predict_config['device'].upper()}")
        print(f"输入来源: {source_desc}")
        print("提示：窗口只会缩小，不会放大原视频。")

        window_name = "YOLO Real-time Detection (No Upscale)"

        # 实时检测循环
        while True:
            ret, frame = cap.read()
            if not ret:
                print("视频流结束或中断")
                break

            # 执行推理
            results = model.predict(
                source=frame,
                stream=True,  # 流式推理生成器
                verbose=False,
                conf=predict_config["conf_thres"],
                iou=predict_config["iou_thres"],
                imgsz=predict_config["imgsz"],
                device=predict_config["device"],
            )

            # 只取第一帧结果
            for result in results:
                annotated_frame = result.plot(line_width=predict_config["line_width"])
                break

            # ====== 仅用于显示：等比缩小到不超过 max_w x max_h，绝不放大 ======
            display_frame, scale = resize_for_display(
                annotated_frame,
                max_w=display_config["max_w"],
                max_h=display_config["max_h"],
                allow_upscale=display_config["allow_upscale"],
            )

            # 可选：在左上角显示显示比例（仅显示，不写入保存视频）
            if scale != 1.0:
                cv2.putText(
                    display_frame,
                    f"Display scale: {scale:.2f}x",
                    (10, 28),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 255, 0),
                    2,
                )

            # 摄像头模式下显示FPS（显示在显示帧上）
            if isinstance(input_source, int):
                fps_disp = cap.get(cv2.CAP_PROP_FPS)
                if not fps_disp or fps_disp == 0:
                    fps_disp = 0.0
                cv2.putText(
                    display_frame, f"FPS(src): {fps_disp:.2f}", (10, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2
                )

            # 显示（显示的是缩小后的 display_frame）
            cv2.imshow(window_name, display_frame)

            # 如保存视频，写入“原始分辨率”的 annotated_frame（不缩放）
            if save_video and video_writer is not None:
                video_writer.write(annotated_frame)

            # 按键退出 q
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

        # 释放资源
        cap.release()
        if video_writer is not None:
            video_writer.release()
        cv2.destroyAllWindows()
        print("✅ 检测结束")
        if save_video and output_path is not None:
            print(f"推理结果视频已保存至: {output_path}")

    except Exception as e:
        print(f"\n❌ 发生错误: {e!s}")
        print("问题排查建议：")
        print("1. 检查视频源是否正确连接或文件路径是否正确")
        print("2. 确认模型文件路径正确")
        print("3. 检查CUDA是否可用（如需GPU加速）")
        print("4. 尝试降低分辨率设置")


if __name__ == "__main__":
    detect_media()
