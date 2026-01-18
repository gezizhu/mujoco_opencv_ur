import cv2
import numpy as np
import glob
from scipy.spatial.transform import Rotation as R
from scipy.optimize import least_squares
import matplotlib.pyplot as plt

class EnhancedChArUcoDetector:
    def __init__(self, dictionary, board, camera_matrix=None, dist_coeffs=None):
        self.dictionary = dictionary
        self.board = board
        self.camera_matrix = camera_matrix
        self.dist_coeffs = dist_coeffs
        
        # 优化后的检测参数
        self.detector_params = self._create_optimized_params()
        
    def _create_optimized_params(self):
        """创建优化的Aruco检测参数"""
        params = cv2.aruco.DetectorParameters()
        
        # 关键参数调整
        params.adaptiveThreshWinSizeMin = 3
        params.adaptiveThreshWinSizeMax = 23
        params.adaptiveThreshWinSizeStep = 10
        params.adaptiveThreshConstant = 7
        
        # 标记检测参数
        params.minMarkerPerimeterRate = 0.02  # 降低要求以检测小标记
        params.maxMarkerPerimeterRate = 4.0
        params.minCornerDistanceRate = 0.05
        params.minMarkerDistanceRate = 0.05
        params.minDistanceToBorder = 3
        
        # 角点精化参数
        params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        params.cornerRefinementWinSize = 5
        params.cornerRefinementMaxIterations = 30
        params.cornerRefinementMinAccuracy = 0.001
        
        # 多边形近似参数
        params.polygonalApproxAccuracyRate = 0.03
        params.minMarkerPerimeterRate = 0.03
        
        return params
    
    def preprocess_image(self, img):
        """
        高级图像预处理
        返回多个预处理版本以供选择
        """
        # 转换为灰度
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        # 1. 基础预处理版本
        # 去噪
        denoised = cv2.fastNlMeansDenoising(gray, h=10, templateWindowSize=7, searchWindowSize=21)
        
        # 2. CLAHE增强对比度
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        clahe_enhanced = clahe.apply(denoised)
        
        # 3. 自适应阈值版本
        adaptive_thresh = cv2.adaptiveThreshold(
            clahe_enhanced, 255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY, 11, 2
        )
        
        # 4. 边缘增强版本
        sobel_x = cv2.Sobel(clahe_enhanced, cv2.CV_64F, 1, 0, ksize=3)
        sobel_y = cv2.Sobel(clahe_enhanced, cv2.CV_64F, 0, 1, ksize=3)
        sobel = np.sqrt(sobel_x**2 + sobel_y**2)
        sobel = np.uint8(np.clip(sobel, 0, 255))
        
        # 融合边缘和原始图像
        edge_enhanced = cv2.addWeighted(clahe_enhanced, 0.7, sobel, 0.3, 0)
        
        return {
            'original': gray,
            'denoised': denoised,
            'clahe': clahe_enhanced,
            'adaptive': adaptive_thresh,
            'edge_enhanced': edge_enhanced
        }
    
    def detect_markers_multi_strategy(self, processed_images):
        """
        多策略标记检测，返回最佳结果
        """
        best_corners = None
        best_ids = None
        best_score = -1
        
        # 尝试不同的预处理图像
        for name, img in processed_images.items():
            # 跳过某些不适合的类型
            if name == 'adaptive' and img.mean() > 200:
                continue  # 图像过亮
            
            detector = cv2.aruco.ArucoDetector(self.dictionary, self.detector_params)
            corners, ids, rejected = detector.detectMarkers(img)
            
            if ids is not None and len(ids) > 0:
                # 计算质量分数
                score = self._calculate_detection_score(corners, ids, img)
                
                if score > best_score:
                    best_score = score
                    best_corners = corners
                    best_ids = ids
                    
        return best_corners, best_ids
    
    def _calculate_detection_score(self, corners, ids, img):
        """计算检测质量分数"""
        score = 0
        
        # 1. 基于检测数量的分数
        score += len(ids) * 10
        
        # 2. 基于标记大小的分数（越大越好）
        for corner_set in corners:
            area = cv2.contourArea(corner_set.reshape(-1, 2))
            score += area * 0.01
        
        # 3. 基于角点质量的分数
        for corner_set in corners:
            # 计算角点对比度
            corner_set = corner_set.reshape(-1, 2)
            for corner in corner_set:
                x, y = int(corner[0]), int(corner[1])
                if 2 < x < img.shape[1]-2 and 2 < y < img.shape[0]-2:
                    patch = img[y-2:y+3, x-2:x+3]
                    if patch.size > 0:
                        contrast = np.std(patch)
                        score += contrast * 0.1
        
        return score
    
    def refine_corners_subpixel(self, corners, img):
        """亚像素级角点精化"""
        refined_corners = []
        
        for corner_set in corners:
            # 转换为适合cornerSubPix的格式
            corners_float = np.float32(corner_set)
            
            # 亚像素精化
            criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 0.00001)
            refined = cv2.cornerSubPix(
                img, corners_float,
                winSize=(7, 7),
                zeroZone=(-1, -1),
                criteria=criteria
            )
            
            refined_corners.append(refined)
        
        return refined_corners
    
    def interpolate_charuco_with_refinement(self, corners, ids, img):
        """带精化的ChArUco角点插值"""
        if ids is None or len(ids) < 4:
            return False, None, None
        
        # 亚像素精化标记角点
        refined_corners = self.refine_corners_subpixel(corners, img)
        
        # 插值ChArUco角点
        charuco_retval, charuco_corners, charuco_ids = cv2.aruco.interpolateCornersCharuco(
            refined_corners, ids, img, self.board
        )
        
        if charuco_retval and charuco_ids is not None and len(charuco_ids) >= 4:
            # 对ChArUco角点进行亚像素精化
            charuco_corners_refined = cv2.cornerSubPix(
                img, np.float32(charuco_corners),
                winSize=(5, 5),
                zeroZone=(-1, -1),
                criteria=(cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 0.0001)
            )
            
            return True, charuco_corners_refined, charuco_ids
        
        return False, None, None
    
    def estimate_board_pose_with_refinement(self, charuco_corners, charuco_ids, img):
        """带优化的标定板位姿估计"""
        if charuco_corners is None or charuco_ids is None:
            return False, None, None
        
        # 初始估计
        retval, rvec, tvec = cv2.aruco.estimatePoseCharucoBoard(
            charuco_corners, charuco_ids, self.board,
            self.camera_matrix, self.dist_coeffs,
            None, None
        )
        
        if not retval:
            return False, None, None
        
        # 非线性优化位姿
        optimized_rvec, optimized_tvec = self._refine_pose_lm(
            rvec, tvec, charuco_corners, charuco_ids
        )
        
        return True, optimized_rvec, optimized_tvec
    
    def _refine_pose_lm(self, rvec, tvec, corners, ids):
        """使用Levenberg-Marquardt优化位姿"""
        # 提取3D点
        obj_points = []
        img_points = []
        
        for i, corner_id in enumerate(ids.flatten()):
            # 获取对应的棋盘格角点3D坐标
            point_3d = self.board.getChessboardCorners()[corner_id]
            obj_points.append(point_3d)
            img_points.append(corners[i])
        
        obj_points = np.array(obj_points, dtype=np.float32).reshape(-1, 3)
        img_points = np.array(img_points, dtype=np.float32).reshape(-1, 2)
        
        # 定义优化函数
        def reprojection_error(params):
            rvec_opt = params[:3].reshape(3, 1)
            tvec_opt = params[3:].reshape(3, 1)
            
            projected, _ = cv2.projectPoints(
                obj_points, rvec_opt, tvec_opt,
                self.camera_matrix, self.dist_coeffs
            )
            
            error = (projected.reshape(-1, 2) - img_points).flatten()
            return error
        
        # 初始参数
        init_params = np.concatenate([rvec.flatten(), tvec.flatten()])
        
        # 使用Levenberg-Marquardt优化
        result = least_squares(
            reprojection_error, init_params,
            method='lm', ftol=1e-8, xtol=1e-8, max_nfev=200
        )
        
        optimized_rvec = result.x[:3].reshape(3, 1)
        optimized_tvec = result.x[3:].reshape(3, 1)
        
        return optimized_rvec, optimized_tvec

# 修改主检测循环
def enhanced_charuco_detection():
    # 参数设置
    squares_x = 8
    squares_y = 6
    square_length = 0.003
    marker_length = 0.00225
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    
    board = cv2.aruco.CharucoBoard(
        size=(squares_x, squares_y),
        squareLength=square_length,
        markerLength=marker_length,
        dictionary=dictionary
    )
    
    # 加载图像
    image_files = sorted(glob.glob("identify_calib_board_data/*.png"))
    if not image_files:
        raise FileNotFoundError("未找到标定图像！")
    
    # 创建增强检测器
    detector = EnhancedChArUcoDetector(dictionary, board)
    
    allCharucoCorners = []
    allCharucoIds = []
    allDetectedMarkers = []
    
    # 统计信息
    detection_stats = {
        'total': 0,
        'success': 0,
        'failed': 0,
        'reprojection_errors': []
    }
    
    for fname in image_files:
        print(f"\n处理图像: {fname}")
        detection_stats['total'] += 1
        
        img = cv2.imread(fname)
        if img is None:
            print(f"  错误: 无法读取图像")
            detection_stats['failed'] += 1
            continue
        
        # 1. 图像预处理
        processed_images = detector.preprocess_image(img)
        
        # 2. 多策略检测标记
        corners, ids = detector.detect_markers_multi_strategy(processed_images)
        
        if ids is not None and len(ids) > 0:
            print(f"  检测到 {len(ids)} 个标记，ID: {ids.flatten().tolist()}")
            
            # 3. 插值ChArUco角点并精化
            success, charuco_corners, charuco_ids = detector.interpolate_charuco_with_refinement(
                corners, ids, processed_images['edge_enhanced']
            )
            
            if success and charuco_ids is not None and len(charuco_ids) >= 4:
                print(f"  成功插值 {len(charuco_ids)} 个ChArUco角点")
                
                allCharucoCorners.append(charuco_corners)
                allCharucoIds.append(charuco_ids)
                allDetectedMarkers.append((corners, ids))
                
                detection_stats['success'] += 1
                
                # 4. 计算重投影误差（如果已标定相机）
                if detector.camera_matrix is not None:
                    retval, rvec, tvec = detector.estimate_board_pose_with_refinement(
                        charuco_corners, charuco_ids, processed_images['edge_enhanced']
                    )
                    
                    if retval:
                        # 计算重投影误差
                        error = detector._calculate_reprojection_error(
                            rvec, tvec, corners, ids
                        )
                        detection_stats['reprojection_errors'].append(error)
                        print(f"  重投影误差: {error:.4f} 像素")
            else:
                print(f"  ChArUco角点不足")
                detection_stats['failed'] += 1
        else:
            print(f"  未检测到标记")
            detection_stats['failed'] += 1
    
    # 打印统计信息
    print(f"\n{'='*50}")
    print(f"检测统计:")
    print(f"  总图像数: {detection_stats['total']}")
    print(f"  成功检测: {detection_stats['success']}")
    print(f"  失败检测: {detection_stats['failed']}")
    print(f"  成功率: {detection_stats['success']/detection_stats['total']*100:.1f}%")
    
    if detection_stats['reprojection_errors']:
        print(f"  平均重投影误差: {np.mean(detection_stats['reprojection_errors']):.4f} 像素")
    
    print(f"{'='*50}")
    
    return allCharucoCorners, allCharucoIds, detection_stats

# 增强的相机标定函数
def enhanced_camera_calibration(allCharucoCorners, allCharucoIds, image_size):
    """增强的相机标定，包含外点剔除"""
    if len(allCharucoCorners) == 0:
        raise ValueError("未检测到足够角点，无法标定")
    
    # 初始标定
    print("进行初始相机标定...")
    retval, cameraMatrix, distCoeffs, rvecs, tvecs = cv2.aruco.calibrateCameraCharuco(
        charucoCorners=allCharucoCorners,
        charucoIds=allCharucoIds,
        board=board,
        imageSize=image_size,
        cameraMatrix=None,
        distCoeffs=None,
        flags=cv2.CALIB_USE_LU
    )
    
    print(f"初始标定重投影误差: {retval:.4f}")
    
    # 计算每个图像的重投影误差
    reprojection_errors = []
    valid_indices = []
    
    for i, (corners, ids) in enumerate(zip(allCharucoCorners, allCharucoIds)):
        if corners is None or ids is None:
            continue
        
        # 计算该图像的重投影误差
        error = compute_image_reprojection_error(
            corners, ids, board, cameraMatrix, distCoeffs, rvecs[i], tvecs[i]
        )
        reprojection_errors.append(error)
        
        # 如果误差在可接受范围内，保留该图像
        if error < 1.0:  # 1像素阈值
            valid_indices.append(i)
    
    print(f"\n初始有效图像数: {len(allCharucoCorners)}")
    print(f"剔除异常值后有效图像数: {len(valid_indices)}")
    
    # 如果剔除太多，调整阈值
    if len(valid_indices) < max(3, len(allCharucoCorners) * 0.5):
        print("警告: 剔除了太多图像，使用较宽松的阈值")
        valid_indices = list(range(len(allCharucoCorners)))
    
    # 使用筛选后的数据重新标定
    if len(valid_indices) >= 3:
        filtered_corners = [allCharucoCorners[i] for i in valid_indices]
        filtered_ids = [allCharucoIds[i] for i in valid_indices]
        
        print("\n使用筛选后的数据进行最终标定...")
        retval, cameraMatrix, distCoeffs, rvecs, tvecs = cv2.aruco.calibrateCameraCharuco(
            charucoCorners=filtered_corners,
            charucoIds=filtered_ids,
            board=board,
            imageSize=image_size,
            cameraMatrix=cameraMatrix,  # 使用初始估计作为起点
            distCoeffs=distCoeffs,
            flags=cv2.CALIB_USE_LU + cv2.CALIB_FIX_K3 + cv2.CALIB_FIX_K4 + cv2.CALIB_FIX_K5
        )
        
        print(f"最终标定重投影误差: {retval:.4f}")
    
    return retval, cameraMatrix, distCoeffs, rvecs, tvecs, valid_indices

def compute_image_reprojection_error(corners, ids, board, camera_matrix, dist_coeffs, rvec, tvec):
    """计算单张图像的重投影误差"""
    # 获取对应的3D点
    obj_points = []
    img_points = []
    
    for i, corner_id in enumerate(ids.flatten()):
        point_3d = board.getChessboardCorners()[corner_id]
        obj_points.append(point_3d)
        img_points.append(corners[i])
    
    obj_points = np.array(obj_points, dtype=np.float32).reshape(-1, 3)
    img_points = np.array(img_points, dtype=np.float32).reshape(-1, 2)
    
    # 投影3D点
    projected, _ = cv2.projectPoints(
        obj_points, rvec, tvec,
        camera_matrix, dist_coeffs
    )
    
    # 计算均方根误差
    error = np.sqrt(np.mean(np.sum((projected.reshape(-1, 2) - img_points)**2, axis=1)))
    return error

# 可视化函数
def visualize_detection_results(img, corners, ids, charuco_corners, charuco_ids):
    """可视化检测结果"""
    img_display = img.copy()
    
    # 绘制检测到的标记
    if ids is not None:
        cv2.aruco.drawDetectedMarkers(img_display, corners, ids)
    
    # 绘制ChArUco角点
    if charuco_corners is not None and charuco_ids is not None:
        cv2.aruco.drawDetectedCornersCharuco(img_display, charuco_corners, charuco_ids)
    
    # 添加统计信息
    if ids is not None:
        cv2.putText(img_display, f"Markers: {len(ids)}", (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    
    if charuco_ids is not None:
        cv2.putText(img_display, f"Charuco Corners: {len(charuco_ids)}", (10, 70),
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    
    return img_display

# 主函数
if __name__ == "__main__":
    # 1. 定义标定板
    squares_x = 8
    squares_y = 6
    square_length = 0.003
    marker_length = 0.00225
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    
    board = cv2.aruco.CharucoBoard(
        size=(squares_x, squares_y),
        squareLength=square_length,
        markerLength=marker_length,
        dictionary=dictionary
    )
    
    # 2. 增强的ChArUco检测
    print("开始增强的ChArUco检测...")
    allCharucoCorners, allCharucoIds, stats = enhanced_charuco_detection()
    
    if len(allCharucoCorners) < 3:
        print("错误: 检测到的有效图像不足3张")
    else:
        # 获取图像尺寸
        sample_img = cv2.imread(sorted(glob.glob("identify_calib_board_data/*.png"))[0])
        image_size = sample_img.shape[1], sample_img.shape[0]  # (width, height)
        
        # 3. 增强的相机标定
        print("\n开始相机标定...")
        retval, cameraMatrix, distCoeffs, rvecs, tvecs, valid_indices = enhanced_camera_calibration(
            allCharucoCorners, allCharucoIds, image_size
        )
        
        # 4. 输出结果
        print("\n" + "="*50)
        print("相机标定结果:")
        print(f"重投影误差: {retval:.4f} 像素")
        print("\n相机内参矩阵:")
        print(cameraMatrix)
        print("\n畸变系数:")
        print(distCoeffs.ravel())
        print(f"\n有效图像数: {len(valid_indices)}")
        print("="*50)
        
        # 5. 保存结果
        np.savez("camera_calibration_enhanced.npz",
                 cameraMatrix=cameraMatrix,
                 distCoeffs=distCoeffs,
                 retval=retval,
                 valid_indices=valid_indices)
        
        print("\n结果已保存到 camera_calibration_enhanced.npz")
        
        # 6. 可选：可视化一些结果
        if len(valid_indices) > 0:
            print("\n可视化示例图像...")
            image_files = sorted(glob.glob("identify_calib_board_data/*.png"))
            
            # 显示前三张成功标定的图像
            for i in range(min(3, len(valid_indices))):
                idx = valid_indices[i]
                img = cv2.imread(image_files[idx])
                
                # 重新检测以可视化
                detector = EnhancedChArUcoDetector(dictionary, board, cameraMatrix, distCoeffs)
                processed = detector.preprocess_image(img)
                corners, ids = detector.detect_markers_multi_strategy(processed)
                
                if ids is not None:
                    success, charuco_corners, charuco_ids = detector.interpolate_charuco_with_refinement(
                        corners, ids, processed['edge_enhanced']
                    )
                    
                    if success:
                        vis_img = visualize_detection_results(
                            img, corners, ids, charuco_corners, charuco_ids
                        )
                        
                        # 估计并绘制坐标轴
                        retval, rvec, tvec = detector.estimate_board_pose_with_refinement(
                            charuco_corners, charuco_ids, processed['edge_enhanced']
                        )
                        
                        if retval:
                            vis_img = cv2.drawFrameAxes(
                                vis_img, cameraMatrix, distCoeffs,
                                rvec, tvec, 0.01
                            )
                        
                        cv2.imshow(f"Detection Result {i+1}", vis_img)
                        cv2.waitKey(1000)
            
            cv2.destroyAllWindows()