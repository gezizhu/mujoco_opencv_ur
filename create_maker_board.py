import cv2
import numpy as np

# 参数设置
squares_x = 8          # 水平方格数
squares_y = 6          # 垂直方格数
square_length = 0.003   # 方格边长（米）
marker_length = 0.00225 # ArUco 标记边长（通常为方格的 75%）
dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)

# 创建 ChArUco 板（新版 API）
board = cv2.aruco.CharucoBoard(
    size=(squares_x, squares_y),
    squareLength=square_length,
    markerLength=marker_length,
    dictionary=dictionary
)

# 生成图像用于可视化或保存
img = board.generateImage((1200, 900))  # 注意：新版用 generateImage()
cv2.imwrite("charuco_board.png", img)

print("ChArUco board saved as 'charuco_board.png'")