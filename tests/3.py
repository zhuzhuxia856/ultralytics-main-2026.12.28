#!/usr/bin/env python3

from pathlib import Path

import cv2
import depthai as dai
import numpy as np

# from depthai_sdk import FPSHandler

# 旋转矩阵（相机坐标系 → 世界坐标系）
R = np.array(
    [[0.99995118, 0.00393865, -0.00906444], [-0.00395214, 0.9999112, -0.00147061], [0.00909587, 0.00150636, 0.99995786]]
)

# 平移向量
T = np.array([-7.52450562, 0.03285352, -0.01587343])  # 单位：mm

numClasses = 80

blob = Path(__file__).parent.joinpath("fangkuai.blob")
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
labelMap = ["F"]
# fmt: on

# Weights to use when blending depth/rgb image (should equal 1.0)
rgbWeight = 0.4
depthWeight = 0.6

topLeft = dai.Point2f(0.4, 0.4)
bottomRight = dai.Point2f(0.6, 0.6)


def updateBlendWeights(percent_rgb):
    """
    Update the rgb and depth weights used to blend depth/rgb image.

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

    # For now, RGB needs fixed focus to properly align with depth.
    # This value was used during calibration
    try:
        calibData = device.readCalibration2()
        calibData.getLensPosition(dai.CameraBoardSocket.RGB)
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
    spatialDetectionNetwork.setConfidenceThreshold(0.1)

    # Yolo specific parameters
    spatialDetectionNetwork.setNumClasses(numClasses)
    spatialDetectionNetwork.setCoordinateSize(4)
    spatialDetectionNetwork.setAnchors([])
    spatialDetectionNetwork.setAnchorMasks({})
    spatialDetectionNetwork.setIouThreshold(0.5)

    # spatial specific parameters
    spatialDetectionNetwork.setBoundingBoxScaleFactor(1)
    spatialDetectionNetwork.setDepthLowerThreshold(10)
    spatialDetectionNetwork.setDepthUpperThreshold(10000)

    # Config
    config = dai.SpatialLocationCalculatorConfigData()
    config.depthThresholds.lowerThreshold = 10
    config.depthThresholds.upperThreshold = 10000
    config.roi = dai.Rect(topLeft, bottomRight)

    spatialLocationCalculator.inputConfig.setWaitForMessage(False)
    spatialLocationCalculator.initialConfig.addROI(config)

    # Linking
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
    """Check if input is ROI or point. If point, convert to ROI."""
    # Limit the point so ROI won't be outside the frame
    if len(roi) == 2:
        if len(roi[0]) == 2:
            roi = [*np.array(roi), [-DELTA, -DELTA], [DELTA, DELTA]]
        else:
            roi = [*np.array([roi, roi]), [-DELTA, -DELTA], [DELTA, DELTA]]
    elif len(roi) == 4:
        roi = [*np.array(roi), [-DELTA, -DELTA], [DELTA, DELTA]]

    roi.clip([DELTA, DELTA], [frame.shape[1] - DELTA, frame.shape[0] - DELTA])

    return roi / frame.shape[1::-1]


def click_and_crop(event, x, y, flags, param):
    # grab references to the global variables
    global refPt, click_roi
    # if the left mouse button was clicked, record the starting
    # (x, y) coordinates and indicate that cropping is being
    # performed
    if event == cv2.EVENT_LBUTTONDOWN:
        refPt = [(x, y)]
    # check to see if the left mouse button was released
    elif event == cv2.EVENT_LBUTTONUP:
        # record the ending (x, y) coordinates and indicate that
        # the cropping operation is finished
        refPt.append((x, y))
        refPt = np.array(refPt)
        click_roi = np.array([np.min(refPt, axis=0), np.max(refPt, axis=0)])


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


# ... (您代码的开头部分保持不变，直到 run() 函数) ...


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
            """Nn data, being the bounding box locations, are in <0..1> range - they need to be normalized with frame
            width/height.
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
            cv2.putText(frame, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)

        def drawDetection(frame, detections):
            """绘制目标检测信息，并将空间坐标从相机系转换到世界坐标系。.

            参数：
                frame: 图像帧
                detections: 目标检测列表
                R: 相机到世界的旋转矩阵（3x3）
                T: 相机到世界的平移向量（3x1）
            """
            i = 0
            for detection in detections:
                bbox = frameNorm(frame, (detection.xmin, detection.ymin, detection.xmax, detection.ymax))
                # center_x = (bbox[0] + bbox[2]) // 2
                # center_y = (bbox[1] + bbox[3]) // 2

                # 只对高压线打印信息
                # if labelMap[detection.label] == "HighVoltageTransmissionLine":
                #     print(f"Center (Image): X={center_x}, Y={center_y}")

                # 相机坐标系下的三维坐标
                if hasattr(detection, "boundingBoxMapping"):
                    Pc = np.array(
                        [detection.spatialCoordinates.x, detection.spatialCoordinates.y, detection.spatialCoordinates.z]
                    )  # 单位：mm

                    # 相机到世界坐标转换
                    Pw = R.T @ (Pc - T.reshape(3))  # reshape 确保 T 是 (3,)
                    # 中心点坐标转换

                    # 打印世界坐标系下的位置
                    print(f"[World] ID {i + 1}: X={int(Pw[0])} mm, Y={int(Pw[1])} mm, Z={int(Pw[2])} mm")

                    # 图像上绘制世界坐标
                    drawText(frame, f"X: {int(Pw[0])} mm", (bbox[0] + 10, bbox[1] + 50))
                    drawText(frame, f"Y: {int(Pw[1])} mm", (bbox[0] + 10, bbox[1] + 65))
                    drawText(frame, f"Z: {int(Pw[2])} mm", (bbox[0] + 10, bbox[1] + 80))

                # 绘制标签和框
                drawText(frame, labelMap[detection.label], (bbox[0] + 10, bbox[1] + 20))
                drawText(frame, f"{detection.confidence:.2%}", (bbox[0] + 10, bbox[1] + 35))
                drawText(frame, f"ID:{i + 1}", (bbox[0] + 10, bbox[1] - 10))
                cv2.rectangle(frame, (bbox[0], bbox[1]), (bbox[2], bbox[3]), (0, 0, 0), 4)
                cv2.rectangle(frame, (bbox[0], bbox[1]), (bbox[2], bbox[3]), (0, 0, 255), 1)

                i += 1

        # ==============================================================================
        # === 主要修改点：替换掉原来的 drawSpatialLocations 函数 ========================
        # ==============================================================================
        def drawSpatialLocations(frame, spatialLocations):
            """绘制空间位置信息，并将坐标从相机系转换到世界坐标系。."""
            # 使用全局定义的 R 和 T
            global R, T

            for depthData in spatialLocations:
                # 1. 获取ROI信息并绘制框
                roi = depthData.config.roi
                roi = roi.denormalize(width=frame.shape[1], height=frame.shape[0])
                xmin = int(roi.topLeft().x)
                ymin = int(roi.topLeft().y)
                xmax = int(roi.bottomRight().x)
                ymax = int(roi.bottomRight().y)

                cv2.rectangle(frame, (xmin, ymin), (xmax, ymax), (0, 0, 0), 4)
                cv2.rectangle(frame, (xmin, ymin), (xmax, ymax), (255, 255, 255), 1)

                # 2. 获取相机坐标系下的坐标
                # 单位是毫米
                x_cam = depthData.spatialCoordinates.x
                y_cam = depthData.spatialCoordinates.y
                z_cam = depthData.spatialCoordinates.z

                # 3. 将坐标转换为NumPy数组并进行坐标变换
                # Pc: 相机坐标系下的点
                Pc = np.array([x_cam, y_cam, z_cam])

                # Pw: 世界坐标系下的点
                # 公式: P_world = R_camera_to_world.T @ (P_camera - T_world_in_camera)
                Pw = R.T @ (Pc - T)

                # 4. 在图像上绘制转换后的世界坐标
                # 使用 f-string 格式化输出，增加 "[W]" 标识以示区别
                drawText(
                    frame,
                    f"X: {int(Pw[0])} mm [W]",  # [W] 代表 World
                    (xmin + 10, ymin + 20),
                )
                drawText(
                    frame,
                    f"Y: {int(Pw[1])} mm [W]",
                    (xmin + 10, ymin + 35),
                )
                drawText(
                    frame,
                    f"Z: {int(Pw[2])} mm [W]",
                    (xmin + 10, ymin + 50),
                )

        # ==============================================================================
        # === 修改结束 ================================================================
        # ==============================================================================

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
                # 调用修改后的函数，它将绘制世界坐标
                drawSpatialLocations(frameRgb, depthDatas)
                cv2.imshow(rgbWindowName, frameRgb)

            if dispData is not None:
                frameDisp = dispData.getFrame()
                frameDisp = (frameDisp * (255 / maxDisparity)).astype(np.uint8)
                frameDisp = cv2.applyColorMap(frameDisp, cv2.COLORMAP_JET)
                frameDisp = np.ascontiguousarray(frameDisp)
                drawDetection(frameDisp, detections)
                # 深度图窗口也会显示世界坐标，如果需要的话
                drawSpatialLocations(frameDisp, depthDatas)

                # cv2.imshow(depthWindowName, frameDisp)

            # Blend when both received
            if frameRgb is not None and frameDisp is not None:
                # Need to have both frames in BGR format before blending
                if len(frameDisp.shape) < 3:
                    frameDisp = cv2.cvtColor(frameDisp, cv2.COLOR_GRAY2BGR)
                blended = cv2.addWeighted(frameRgb, rgbWeight, frameDisp, depthWeight, 0)

                drawDetection(blended, detections)
                # 混合窗口也会显示世界坐标
                drawSpatialLocations(blended, depthDatas)

                if click_roi is not None:
                    (
                        [topLeft.x, topLeft.y],
                        [
                            bottomRight.x,
                            bottomRight.y,
                        ],
                    ) = check_input(click_roi, blended)
                    click_roi = None
                    newConfig = True

                # cv2.imshow(blendedWindowName, blended)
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
            elif key == ord("d") and bottomRight.x + stepSize <= 1:
                topLeft.x += stepSize
                bottomRight.x += stepSize
                newConfig = True

            if newConfig:
                config = dai.SpatialLocationCalculatorConfigData()
                config.depthThresholds.lowerThreshold = 100
                config.depthThresholds.upperThreshold = 10000
                config.roi = dai.Rect(topLeft, bottomRight)
                config.calculationAlgorithm = dai.SpatialLocationCalculatorAlgorithm.AVERAGE
                cfg = dai.SpatialLocationCalculatorConfig()
                cfg.addROI(config)
                spatialCalcConfigInQueue.send(cfg)
                newConfig = False

    # def send(send_data):
    #     if (set.isOpen()):
    #         set.write(send_data.encode('utf-8'))  # 编码
    #         print("发送成功", send_data)
    #     else:
    #         print("发送失败！")


if __name__ == "__main__":
    refPt = None
    click_roi = None
    run()
