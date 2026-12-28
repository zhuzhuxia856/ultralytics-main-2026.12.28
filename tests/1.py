#!/usr/bin/env python3
# coding=utf-8

from pathlib import Path

import cv2
import depthai as dai
import numpy as np
# from depthai_sdk import FPSHandler

numClasses = 80

blob = Path(__file__).parent.joinpath("hhh.blob")
model = dai.OpenVINO.Blob(blob)
dim = next(iter(model.networkInputs.values())).dims
W, H = dim[:2]

output_name, output_tenser = next(iter(model.networkOutputs.items()))
if "yolov6" in output_name:
    numClasses = output_tenser.dims[2] - 5
else:
    numClasses = output_tenser.dims[2] // 3 - 5

# fmt: off
# labelMap = [
#     "person",         "bicycle",    "car",           "motorbike",     "aeroplane",   "bus",           "train",
#     "truck",          "boat",       "traffic light", "fire hydrant",  "stop sign",   "parking meter", "bench",
#     "bird",           "cat",        "dog",           "horse",         "sheep",       "cow",           "elephant",
#     "bear",           "zebra",      "giraffe",       "backpack",      "umbrella",    "handbag",       "tie",
#     "suitcase",       "frisbee",    "skis",          "snowboard",     "sports ball", "kite",          "baseball bat",
#     "baseball glove", "skateboard", "surfboard",     "tennis racket", "bottle",      "wine glass",    "cup",
#     "fork",           "knife",      "spoon",         "bowl",          "banana",      "apple",         "sandwich",
#     "orange",         "broccoli",   "carrot",        "hot dog",       "pizza",       "donut",         "cake",
#     "chair",          "sofa",       "pottedplant",   "bed",           "diningtable", "toilet",        "tvmonitor",
#     "laptop",         "mouse",      "remote",        "keyboard",      "cell phone",  "microwave",     "oven",
#     "toaster",        "sink",       "refrigerator",  "book",          "clock",       "vase",          "scissors",
#     "teddy bear",     "hair drier", "toothbrush"
# ]
labelMap = ["Steel"]
# fmt: on

# Weights to use when blending depth/rgb image (should equal 1.0)
rgbWeight = 0.4
depthWeight = 0.6

topLeft = dai.Point2f(0.4, 0.4)
bottomRight = dai.Point2f(0.6, 0.6)

def updateBlendWeights(percent_rgb):
    """
    Update the rgb and depth weights used to blend depth/rgb image

    @param[in] percent_rgb The rgb weight expressed as a percentage (0..100)
    """
    global depthWeight
    global rgbWeight
    rgbWeight = float(percent_rgb) / 100.0
    depthWeight = 1.0 - rgbWeight


def create_pipeline(device):
    monoResolution = dai.MonoCameraProperties.SensorResolution.THE_720_P
    # Create pipeline
    pipeline = dai.Pipeline()

    # Define sources and outputs
    camRgb = pipeline.create(dai.node.ColorCamera)
    left = pipeline.create(dai.node.MonoCamera)
    right = pipeline.create(dai.node.MonoCamera)
    stereo = pipeline.create(dai.node.StereoDepth)
    spatialLocationCalculator = pipeline.create(dai.node.SpatialLocationCalculator)
    spatialDetectionNetwork = pipeline.create(dai.node.YoloSpatialDetectionNetwork)

    xoutRgb = pipeline.create(dai.node.XLinkOut)
    disparityOut = pipeline.create(dai.node.XLinkOut)
    xoutNN = pipeline.create(dai.node.XLinkOut)

    xoutSpatialData = pipeline.create(dai.node.XLinkOut)
    xinSpatialCalcConfig = pipeline.create(dai.node.XLinkIn)

    xoutRgb.setStreamName("image")
    disparityOut.setStreamName("disp")
    xoutNN.setStreamName("detections")

    xoutSpatialData.setStreamName("spatialData")
    xinSpatialCalcConfig.setStreamName("spatialCalcConfig")

    # Properties
    camRgb.setBoardSocket(dai.CameraBoardSocket.RGB)
    camRgb.setResolution(dai.ColorCameraProperties.SensorResolution.THE_1080_P)
    camRgb.setFps(30)
    camRgb.setIspScale(2, 3)
    camRgb.setPreviewSize(W, H)
    camRgb.setInterleaved(False)
    camRgb.setPreviewKeepAspectRatio(False)

    # # 1080p
    # camRgb.setResolution(dai.ColorCameraProperties.SensorResolution.THE_1080_P)
    # camRgb.setPreviewSize(640, 640)  # 给 YOLO 模型输入
    # camRgb.setVideoSize(1920, 1080)  # 用于显示（主机获取）
    # camRgb.setInterleaved(False)
    # camRgb.setPreviewKeepAspectRatio(False)
    #
    # # # 连接 ISP（完整视频帧）用于显示
    # # camRgb.video.link(xoutRgb.input)
    # #
    # # # 连接 preview（缩放后送给神经网络）
    # # camRgb.preview.link(spatialDetectionNetwork.input)

    # For now, RGB needs fixed focus to properly align with depth.
    # This value was used during calibration
    try:
        calibData = device.readCalibration2()
        lensPosition = calibData.getLensPosition(dai.CameraBoardSocket.RGB)
        # if lensPosition:
        #     camRgb.initialControl.setManualFocus(lensPosition)
    except:
        raise
    left.setResolution(monoResolution)
    left.setBoardSocket(dai.CameraBoardSocket.LEFT)
    left.setFps(30)
    right.setResolution(monoResolution)
    right.setBoardSocket(dai.CameraBoardSocket.RIGHT)
    right.setFps(30)

    stereo.setDefaultProfilePreset(dai.node.StereoDepth.PresetMode.HIGH_DENSITY)
    # LR-check is required for depth alignment
    stereo.setLeftRightCheck(True)
    stereo.setDepthAlign(dai.CameraBoardSocket.RGB)

    # Network specific settings
    spatialDetectionNetwork.setBlob(model)
    spatialDetectionNetwork.setConfidenceThreshold(0.8)

    # Yolo 特定参数
    spatialDetectionNetwork.setNumClasses(numClasses)
    spatialDetectionNetwork.setCoordinateSize(4)
    spatialDetectionNetwork.setAnchors([])
    spatialDetectionNetwork.setAnchorMasks({})
    spatialDetectionNetwork.setIouThreshold(0.5)

    # 空间特定参数
    spatialDetectionNetwork.setBoundingBoxScaleFactor(1)
    spatialDetectionNetwork.setDepthLowerThreshold(500)
    spatialDetectionNetwork.setDepthUpperThreshold(2000)

    # Config
    config = dai.SpatialLocationCalculatorConfigData()
    config.depthThresholds.lowerThreshold = 10
    config.depthThresholds.upperThreshold = 10000
    config.roi = dai.Rect(topLeft, bottomRight)

    spatialLocationCalculator.inputConfig.setWaitForMessage(False)
    spatialLocationCalculator.initialConfig.addROI(config)

    # 连接节点
    camRgb.isp.link(xoutRgb.input)
    camRgb.preview.link(spatialDetectionNetwork.input)

    left.out.link(stereo.left)
    right.out.link(stereo.right)

    stereo.disparity.link(disparityOut.input)
    # stereo.depth.link(spatialLocationCalculator.inputDepth)
    stereo.depth.link(spatialDetectionNetwork.inputDepth)

    spatialDetectionNetwork.passthroughDepth.link(spatialLocationCalculator.inputDepth)
    spatialDetectionNetwork.out.link(xoutNN.input)

    spatialLocationCalculator.out.link(xoutSpatialData.input)

    xinSpatialCalcConfig.out.link(spatialLocationCalculator.inputConfig)

    return pipeline, stereo.initialConfig.getMaxDisparity()


def check_input(roi, frame, DELTA=5):
    """
    Check if input is ROI or point. If point, convert to ROI
    """
    # Limit the point so ROI won't be outside the frame
    if len(roi) == 2:
        if len(roi[0]) == 2:
            roi = np.array(roi) + [[-DELTA, -DELTA], [DELTA, DELTA]]
        else:
            roi = np.array([roi, roi]) + [[-DELTA, -DELTA], [DELTA, DELTA]]
    elif len(roi) == 4:
        roi = np.array(roi) + [[-DELTA, -DELTA], [DELTA, DELTA]]

    roi.clip([DELTA, DELTA], [frame.shape[1] - DELTA, frame.shape[0] - DELTA])

    return roi / frame.shape[1::-1]


def click_and_crop(event, x, y, flags, param):
    # grab references to the global variables
    global refPt, click_roi
    # if the left mouse button was clicked, record the starting
    # (x, y) coordinates and indicate that cropping is being
    # performed
    crop1 = False
    if event == cv2.EVENT_LBUTTONDOWN:
        refPt = [(x, y)]
    # check to see if the left mouse button was released
    elif event == cv2.EVENT_LBUTTONUP:
        # record the ending (x, y) coordinates and indicate that
        # the cropping operation is finished
        refPt.append((x, y))
        refPt = np.array(refPt)
        click_roi = np.array([np.min(refPt, axis=0), np.max(refPt, axis=0)])
        crop1 = True

# def click_and_crop2(event, x, y, flags, param):
#     # grab references to the global variables
#     global refPt2, click_roi2
#     # if the left mouse button was clicked, record the starting
#     # (x, y) coordinates and indicate that cropping is being
#     # performed
#     if event == cv2.EVENT_LBUTTONDOWN:
#         refPt2 = [(x, y)]
#     # check to see if the left mouse button was released
#     elif event == cv2.EVENT_LBUTTONUP:
#         # record the ending (x, y) coordinates and indicate that
#         # the cropping operation is finished
#         refPt2.append((x, y))
#         refPt2 = np.array(refPt2)
#         click_roi2 = np.array([np.min(refPt2, axis=0), np.max(refPt2, axis=0)])



def run():
    global refPt, click_roi
    # Connect to device and start pipeline
    with dai.Device() as device:
        pipeline, maxDisparity = create_pipeline(device)
        device.startPipeline(pipeline)

        frameRgb = None
        frameDisp = None
        depthDatas = []
        detections = []

        stepSize = 0.01
        newConfig = False

        # Configure windows; trackbar adjusts blending ratio of rgb/depth
        rgbWindowName = "rgb"
        depthWindowName = "depth"
        blendedWindowName = "rgb-depth"
        cv2.namedWindow(rgbWindowName)
        cv2.namedWindow(depthWindowName)
        cv2.namedWindow(blendedWindowName)
        cv2.createTrackbar(
            "RGB Weight %",
            blendedWindowName,
            int(rgbWeight * 100),
            100,
            updateBlendWeights,
        )
        cv2.setMouseCallback(rgbWindowName, click_and_crop)
        cv2.setMouseCallback(depthWindowName, click_and_crop)
        cv2.setMouseCallback(blendedWindowName, click_and_crop)

        print("Use WASD keys to move ROI!")

        spatialCalcConfigInQueue = device.getInputQueue("spatialCalcConfig")
        imageQueue = device.getOutputQueue("image")
        dispQueue = device.getOutputQueue("disp")
        spatialDataQueue = device.getOutputQueue("spatialData")
        detectQueue = device.getOutputQueue(name="detections")

        def frameNorm(frame, bbox):
            """
            nn data, being the bounding box locations, are in <0..1> range
            - they need to be normalized with frame width/height
            """
            normVals = np.full(len(bbox), frame.shape[0])
            normVals[::2] = frame.shape[1]
            return (np.clip(np.array(bbox), 0, 1) * normVals).astype(int)

        def drawText(frame, text, org, color=(255, 255, 255)):
            cv2.putText(
                frame,
                text,
                org,
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 0, 0),
                4,
                cv2.LINE_AA,
            )
            cv2.putText(
                frame, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA
            )



        def drawDetection(frame, detections):
            i = 0
            for detection in detections:
                bbox = frameNorm(
                    frame,
                    (detection.xmin, detection.ymin, detection.xmax, detection.ymax),
                )
                drawText(
                    frame,
                    labelMap[detection.label],
                    (bbox[0] + 10, bbox[1] + 20),
                )
                drawText(
                    frame,
                    f"{detection.confidence:.2%}",
                    (bbox[0] + 10, bbox[1] + 35),
                )
                drawText(
                    frame,
                    f"ID:{i + 1}",
                    (bbox[0] + 10, bbox[1] - 10),
                )
                cv2.rectangle(
                    frame, (bbox[0], bbox[1]), (bbox[2], bbox[3]), (0, 0, 0), 4
                )
                cv2.rectangle(
                    frame, (bbox[0], bbox[1]), (bbox[2], bbox[3]), (0, 0, 255), 1
                )
                if hasattr(detection, "boundingBoxMapping"):
                    drawText(
                        frame,
                        f"X: {int(detection.spatialCoordinates.x)} mm",
                        (bbox[0] + 10, bbox[1] + 50),
                    )
                    drawText(
                        frame,
                        f"Y: {int(detection.spatialCoordinates.y)} mm",
                        (bbox[0] + 10, bbox[1] + 65),
                    )
                    drawText(
                        frame,
                        f"Z: {int(detection.spatialCoordinates.z)} mm",
                        (bbox[0] + 10, bbox[1] + 80),
                    )
                    i += 1
                    # print(detection.label)
                    # print(f"X: {int(detection.spatialCoordinates.x)} mm")
                    # print(f"Y: {int(detection.spatialCoordinates.y)} mm")
                    # print(f"Z: {int(detection.spatialCoordinates.z)} mm")

        def drawSpatialLocations(frame, spatialLocations):
            for depthData in spatialLocations:
                roi = depthData.config.roi
                roi = roi.denormalize(width=frame.shape[1], height=frame.shape[0])
                xmin = int(roi.topLeft().x)
                ymin = int(roi.topLeft().y)
                xmax = int(roi.bottomRight().x)
                ymax = int(roi.bottomRight().y)

                cv2.rectangle(frame, (xmin, ymin), (xmax, ymax), (0, 0, 0), 4)
                cv2.rectangle(frame, (xmin, ymin), (xmax, ymax), (255, 255, 255), 1)
                drawText(
                    frame,
                    f"X: {int(depthData.spatialCoordinates.x)} mm",
                    (xmin + 10, ymin + 20),
                )
                drawText(
                    frame,
                    f"Y: {int(depthData.spatialCoordinates.y)} mm",
                    (xmin + 10, ymin + 35),
                )
                drawText(
                    frame,
                    f"Z: {int(depthData.spatialCoordinates.z)} mm",
                    (xmin + 10, ymin + 50),
                )
                # print(f"X: {int(depthData.spatialCoordinates.x)} mm")
                # print(f"Y: {int(depthData.spatialCoordinates.y)} mm")
                # print(f"Z: {int(depthData.spatialCoordinates.z)} mm")
                # send(str(depthData.spatialCoordinates.x))
                # send(str(depthData.spatialCoordinates.y))
                # send(str(depthData.spatialCoordinates.z))

        while not device.isClosed():
            imageData = imageQueue.tryGet()
            dispData = dispQueue.tryGet()
            spatialData = spatialDataQueue.tryGet()
            detData = detectQueue.tryGet()

            if spatialData is not None:
                depthDatas = spatialData.getSpatialLocations()

            if detData is not None:
                detections = detData.detections

            # for i in range(len(detections)):
            #     print(i, detections[i])

            if imageData is not None:
                frameRgb = imageData.getCvFrame()
                drawDetection(frameRgb, detections)
                drawSpatialLocations(frameRgb, depthDatas)
                cv2.imshow(rgbWindowName, frameRgb)

            if dispData is not None:
                frameDisp = dispData.getFrame()
                frameDisp = (frameDisp * (255 / maxDisparity)).astype(np.uint8)
                frameDisp = cv2.applyColorMap(frameDisp, cv2.COLORMAP_JET)
                frameDisp = np.ascontiguousarray(frameDisp)
                drawDetection(frameDisp, detections)
                drawSpatialLocations(frameDisp, depthDatas)

                cv2.imshow(depthWindowName, frameDisp)

            # Blend when both received
            if frameRgb is not None and frameDisp is not None:
                # Need to have both frames in BGR format before blending
                if len(frameDisp.shape) < 3:
                    frameDisp = cv2.cvtColor(frameDisp, cv2.COLOR_GRAY2BGR)
                blended = cv2.addWeighted(
                    frameRgb, rgbWeight, frameDisp, depthWeight, 0
                )

                drawDetection(blended, detections)
                drawSpatialLocations(blended, depthDatas)


                if click_roi is not None:
                    [topLeft.x, topLeft.y], [
                        bottomRight.x,
                        bottomRight.y,
                    ] = check_input(click_roi, blended)
                    click_roi = None
                    newConfig = True

                cv2.imshow(blendedWindowName, blended)
                frameRgb = None
                frameDisp = None
                spatialData = []

            key = cv2.waitKey(1)
            if key == ord("q"):
                break
            elif key == ord("w"):
                if topLeft.y - stepSize >= 0:
                    topLeft.y -= stepSize
                    bottomRight.y -= stepSize
                    newConfig = True
            elif key == ord("a"):
                if topLeft.x - stepSize >= 0:
                    topLeft.x -= stepSize
                    bottomRight.x -= stepSize
                    newConfig = True
            elif key == ord("s"):
                if bottomRight.y + stepSize <= 1:
                    topLeft.y += stepSize
                    bottomRight.y += stepSize
                    newConfig = True
            elif key == ord("d"):
                if bottomRight.x + stepSize <= 1:
                    topLeft.x += stepSize
                    bottomRight.x += stepSize
                    newConfig = True

            if newConfig:
                config = dai.SpatialLocationCalculatorConfigData()
                config.depthThresholds.lowerThreshold = 100
                config.depthThresholds.upperThreshold = 10000
                config.roi = dai.Rect(topLeft, bottomRight)
                config.calculationAlgorithm = (
                    dai.SpatialLocationCalculatorAlgorithm.AVERAGE
                )
                cfg = dai.SpatialLocationCalculatorConfig()
                cfg.addROI(config)
                spatialCalcConfigInQueue.send(cfg)
                newConfig = False

# def send(send_data):
#     if (ser.isOpen()):
#         ser.write(send_data.encode('utf-8'))  # 编码
#         print("发送成功", send_data)
#     else:
#         print("发送失败！")



def detect_high_voltage_lines(model_path: str, class_id: int = 0, conf_thresh: float = 0.5):
    """
    使用 OAK 相机检测高压输电线，输出其坐标。

    参数:
        model_path: 训练好的 YOLOv11 .blob 模型路径
        class_id: 高压输电线对应的类别ID（默认是0）
        conf_thresh: 置信度阈值（默认是0.5）
    """
    pipeline = dai.Pipeline()

    # 相机设置
    camRgb = pipeline.create(dai.node.ColorCamera)
    camRgb.setPreviewSize(640, 640)
    camRgb.setResolution(dai.ColorCameraProperties.SensorResolution.THE_1080_P)
    camRgb.setInterleaved(False)

    # 网络设置
    detectionNetwork = pipeline.create(dai.node.YoloDetectionNetwork)
    detectionNetwork.setBlobPath(model_path)
    detectionNetwork.setConfidenceThreshold(conf_thresh)
    detectionNetwork.setNumClasses(1)  # 根据你的模型类别数调整
    detectionNetwork.setCoordinateSize(4)
    detectionNetwork.setIouThreshold(0.4)

    # 链接
    camRgb.preview.link(detectionNetwork.input)

    xoutRgb = pipeline.create(dai.node.XLinkOut)
    xoutRgb.setStreamName("rgb")
    camRgb.preview.link(xoutRgb.input)

    xoutNN = pipeline.create(dai.node.XLinkOut)
    xoutNN.setStreamName("detections")
    detectionNetwork.out.link(xoutNN.input)

    # 启动设备
    with dai.Device(pipeline) as device:
        rgbQueue = device.getOutputQueue(name="rgb", maxSize=4, blocking=False)
        detectionQueue = device.getOutputQueue(name="detections", maxSize=4, blocking=False)

        print("开始检测高压输电线，按 'q' 退出...")
        while True:
            inRgb = rgbQueue.get()
            inDet = detectionQueue.get()

            frame = inRgb.getCvFrame()
            detections = inDet.detections

            for detection in detections:
                if detection.label == class_id:
                    x1 = int(detection.xmin * frame.shape[1])
                    y1 = int(detection.ymin * frame.shape[0])
                    x2 = int(detection.xmax * frame.shape[1])
                    y2 = int(detection.ymax * frame.shape[0])

                    print(f"检测到高压输电线，坐标: 左上({x1}, {y1}) 右下({x2}, {y2})")
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
                    cv2.putText(frame, "High Voltage Line", (x1, y1 - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)

            cv2.imshow("High Voltage Detection", frame)
            if cv2.waitKey(1) == ord('q'):
                break

    cv2.destroyAllWindows()




if __name__ == "__main__":

    refPt = None
    click_roi = None
    run()

    model_path = "hhh.blob"
    class_id = 2  # 假设高压输电线的类别编号为 0
    conf_thresh = 0.5

    # 调用检测函数
    detect_high_voltage_lines(model_path, class_id, conf_thresh)

