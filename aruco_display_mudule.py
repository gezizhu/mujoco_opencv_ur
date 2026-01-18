# 在visual_servo_module.py的顶部添加导入
import cv2
import numpy as np
import cv2.aruco as aruco

class ArucoDisplayController:
    # ... 保持原有的初始化代码 ...
    
    def __init__(self, model, data, camera_name, target_name, resolution, lambda_gain=0.03):
        # ... 保持原有的初始化代码 ...
        
        # 加载相机标定参数
        self.camera_matrix = None
        self.dist_coeffs = None
        self.resolution = resolution
        self.load_camera_calibration("camera_calibration.npz")
        
        # ArUco检测相关参数
        self.aruco_dict = aruco.getPredefinedDictionary(aruco.DICT_4X4_50)
        self.aruco_params = aruco.DetectorParameters()
        
        # ArUco标记尺寸（单位：米）- 根据你的实际标记大小设置
        self.marker_length = 0.03  # 假设标记边长为5cm
       
        
    def load_camera_calibration(self, calibration_file):
        """加载相机标定参数"""
        try:
            calibration_data = np.load(calibration_file)
            self.camera_matrix = calibration_data['camera_matrix']
            self.dist_coeffs = calibration_data['dist_coeffs']
            print(f"视觉伺服控制器: 已加载相机标定参数")
            print(f"相机内参矩阵:\n{self.camera_matrix}")
            print(f"畸变系数: {self.dist_coeffs}")
        except Exception as e:
            print(f"视觉伺服控制器警告: 无法加载相机标定参数 - {e}")
            # 使用默认值
            self.camera_matrix = np.array([
                [500, 0, self.resolution[0]/2],
                [0, 500, self.resolution[1]/2],
                [0, 0, 1]
            ], dtype=np.float32)
            self.dist_coeffs = np.zeros((4, 1))
    
    def detect_aruco_markers(self, image, draw_axes=True):
        """
        检测ArUco标记并估计位姿
        
        参数:
        - image: 输入图像
        - draw_axes: 是否绘制坐标系
        
        返回:
        - image_with_markers: 带有标记检测结果的图像
        - marker_poses: 检测到的标记位姿列表 [(rvec, tvec, marker_id), ...]
        """
        image_with_markers = image.copy()
        marker_poses = []
        
        if self.camera_matrix is None:
            print("警告: 相机内参未加载，无法进行位姿估计")
            return image_with_markers, marker_poses
        
        # 转换为灰度图
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        #gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
        
        # 检测ArUco标记
        corners, ids, rejected = aruco.detectMarkers(
            gray, self.aruco_dict, parameters=self.aruco_params
        )
        
        if ids is not None:
            # 估计标记位姿
            rvecs, tvecs, _ = aruco.estimatePoseSingleMarkers(
                corners, self.marker_length, self.camera_matrix, self.dist_coeffs
            )
            
            # 绘制检测到的标记
            image_with_markers = aruco.drawDetectedMarkers(image_with_markers, corners, ids)
            
            # 为每个标记绘制坐标系
            if draw_axes: 
                for i in range(len(ids)):
                    image_with_markers = cv2.drawFrameAxes(
                        image_with_markers, 
                        self.camera_matrix, 
                        self.dist_coeffs, 
                        rvecs[i], 
                        tvecs[i], 
                        self.marker_length * 0.5
                    )
                    
                    # 保存位姿信息
                    marker_poses.append({
                        'id': ids[i][0],
                        'rvec': rvecs[i],
                        'tvec': tvecs[i],
                        'corners': corners[i]
                    })
                    
                    # 在图像上显示位姿信息
                    pos_text = f"ID {ids[i][0]}: Pos={tvecs[i][0].round(3)}"
                    cv2.putText(
                        image_with_markers, pos_text,
                        (int(corners[i][0][0][0]), int(corners[i][0][0][1]) - 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2
                    )
            
            print(f"检测到 {len(ids)} 个ArUco标记: {ids.flatten()}")
            
        return image_with_markers, marker_poses