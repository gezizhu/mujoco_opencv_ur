import cv2
import numpy as np
import glob

# -----------------------------
# 1. 定义 ChArUco 板参数
# -----------------------------
# 参数设置
squares_x = 8          # 水平方格数
squares_y = 6          # 垂直方格数
square_length = 0.03   # 方格边长（米）
marker_length = 0.0225 # ArUco 标记边长（通常为方格的 75%）
dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
params = cv2.aruco.DetectorParameters()
params.adaptiveThreshConstant = 7
params.minMarkerDistanceRate = 0.02
params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
params.cornerRefinementWinSize = 5  # 窗口大小（必须是奇数）
params.cornerRefinementMaxIterations = 30  # 最大迭代次数
params.cornerRefinementMinAccuracy = 0.01  # 最小精度

# 创建 ChArUco 板（新版 API）
board = cv2.aruco.CharucoBoard(
    size=(squares_x, squares_y),
    squareLength=square_length,
    markerLength=marker_length,
    dictionary=dictionary
)
# 可选：生成并保存标定板图像用于打印
# img = board.generateImage((800, 600), marginSize=20)
# cv2.imwrite("charuco_board.png", img)

# -----------------------------
# 2. 加载图像
# -----------------------------
image_files = sorted(glob.glob("identify_calib_board_data/*.png"))  # 替换为你的图像路径
if not image_files:
    raise FileNotFoundError("未找到标定图像！")

allCharucoCorners = []
allCharucoIds = []

# -----------------------------
# 3. 检测每张图中的 ChArUco 角点
# -----------------------------
for fname in image_files:
    img = cv2.imread(fname)
    
    
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # 检测 ArUco 标记
    corners, ids, _ = cv2.aruco.detectMarkers(gray, dictionary,parameters=params)
    # 在 detectMarkers 后添加
    print(f"图像 {fname} 检测到 {len(ids)} 个标记，ID: {ids.flatten().tolist()}")
    if ids is not None and len(ids) > 0:
        # 插值 ChArUco 角点
        charuco_retval, charuco_corners, charuco_ids = cv2.aruco.interpolateCornersCharuco(
            corners, ids, gray, board
        )
        if charuco_retval and charuco_ids is not None and len(charuco_ids) >= 4:
            allCharucoCorners.append(charuco_corners)
            allCharucoIds.append(charuco_ids)

print(f"成功检测到 {len(allCharucoCorners)} 张有效图像")

# -----------------------------
# 4. 相机标定
# -----------------------------
if len(allCharucoCorners) == 0:
    raise ValueError("未检测到足够角点，无法标定")

retval, cameraMatrix, distCoeffs, rvecs, tvecs = cv2.aruco.calibrateCameraCharuco(
    charucoCorners=allCharucoCorners,
    charucoIds=allCharucoIds,
    board=board,
    imageSize=gray.shape[::-1],  # (width, height)
    cameraMatrix=None,
    distCoeffs=None
)


# -----------------------------
# 5. 输出结果
# -----------------------------
print("标定成功！")
print("相机内参矩阵:\n", cameraMatrix)
print("畸变系数:\n", distCoeffs.ravel())

# -----------------------------
# 6. 保存结果（可选）
# -----------------------------
np.savez("camera_calibration.npz", cameraMatrix=cameraMatrix, distCoeffs=distCoeffs)