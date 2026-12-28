from turtle import clear
from ultralytics import YOLO
from pathlib import Path

def main():
    # 数据配置文件路径（建议用双斜杠，或换成正斜杠，或用原始字符串）
    data_yaml = r"D:\ultralytics-main\shujuzengqiang\data.yaml"

    # 预训练权重路径（你需要自己下载 yolov13.pt 放在这个位置）
    weights_path = r"D:\ultralytics-main\yolo11n.pt"

    # 输出目录
    project_dir = r"D:\ultralytics-main\output\runs"

    # 创建输出目录（如果不存在）
    Path(project_dir).mkdir(parents=True, exist_ok=True)

    # 初始化模型
    model = YOLO(r'D:\ultralytics-main\ultralytics\cfg\models\11\yolo11.yaml')
    # model = YOLO(weights_path)


    # 启动训练
    model.train(
        data=data_yaml,
        imgsz=(640,384),
        epochs=500,
        batch=5,
        project=project_dir,
        name="YOLOV11",
        device=0,         # 使用GPU: 0，如果没有GPU可用可以设为 'cpu'
        exist_ok=True
    )

if __name__ == "__main__":
    main()
