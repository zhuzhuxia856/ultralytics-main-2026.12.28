import os
import cv2

def extract_frames(
    video_path: str,
    out_dir: str,
    mode: str = "every_n_frames",   # "every_n_frames" | "fps" | "timestamps"
    every_n: int = 30,              # mode=every_n_frames 时：每 N 帧抽 1 张
    target_fps: float = 2.0,        # mode=fps 时：每秒抽 target_fps 张
    start_sec: float = 0.0,         # mode=timestamps 时：起始秒
    end_sec: float = None,          # mode=timestamps 时：结束秒(None=到结尾)
    jpg_quality: int = 95,          # 0-100
    resize_to=None                  # 例如 (1280, 720) 或 None
):
    os.makedirs(out_dir, exist_ok=True)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"无法打开视频: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

    print(f"[INFO] video: {video_path}")
    print(f"[INFO] fps={fps:.3f}, total_frames={total}, size={width}x{height}")

    # 计算抽帧步长
    if mode == "every_n_frames":
        step = max(1, int(every_n))
        frame_indices = None  # 顺序读取，用 step 控制
    elif mode == "fps":
        if fps <= 0:
            raise RuntimeError("读不到视频 FPS，无法用 mode='fps'。请改用 every_n_frames。")
        step = max(1, int(round(fps / max(0.0001, target_fps))))
        frame_indices = None
        print(f"[INFO] mode=fps, target_fps={target_fps}, step={step} frames")
    elif mode == "timestamps":
        if fps <= 0:
            raise RuntimeError("读不到视频 FPS，无法用 mode='timestamps'。请改用 every_n_frames。")
        if end_sec is None:
            end_sec = total / fps if total > 0 else 1e18
        start_frame = int(max(0, start_sec * fps))
        end_frame = int(max(start_frame, end_sec * fps))
        frame_indices = set(range(start_frame, min(end_frame, total if total > 0 else end_frame)))
        step = 1
        print(f"[INFO] mode=timestamps, frames [{start_frame}, {end_frame})")
    else:
        raise ValueError("mode 只能是 'every_n_frames' | 'fps' | 'timestamps'")

    saved = 0
    idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        take = False
        if frame_indices is not None:
            take = (idx in frame_indices)
        else:
            take = (idx % step == 0)

        if take:
            if resize_to is not None:
                frame = cv2.resize(frame, resize_to, interpolation=cv2.INTER_AREA)

            out_path = os.path.join(out_dir, f"frame_{idx:06d}.jpg")
            cv2.imwrite(out_path, frame, [int(cv2.IMWRITE_JPEG_QUALITY), int(jpg_quality)])
            saved += 1

        idx += 1

    cap.release()
    print(f"[DONE] saved {saved} frames to: {out_dir}")


if __name__ == "__main__":
    # ✅ 示例 1：每 30 帧抽 1 张（大约：30fps 视频 => 每秒 1 张）
    # extract_frames(
    #     video_path=r"D:\your_video.mp4",
    #     out_dir=r"D:\frames_out",
    #     mode="every_n_frames",
    #     every_n=30
    # )

    # ✅ 示例 2：按“每秒 2 张”抽（推荐）
    extract_frames(
        video_path=r"D:\ultralytics-main\ (1).mp4",
        out_dir=r"D:\ultralytics-main\chouzheng",
        mode="fps",
        target_fps=2.0
    )

    # ✅ 示例 3：只抽 10s~20s 的所有帧（或配合 every_n 也行）
    # extract_frames(
    #     video_path=r"D:\your_video.mp4",
    #     out_dir=r"D:\frames_10_20",
    #     mode="timestamps",
    #     start_sec=10,
    #     end_sec=20
    # )