import cv2
import numpy as np
import glob
import os
from scipy.spatial.transform import Rotation as R

# -----------------------------
# 1. 加载已标定的相机参数
# -----------------------------
calib_data = np.load("camera_calibration.npz")
camera_matrix = calib_data['cameraMatrix']
dist_coeffs = calib_data['distCoeffs']*0.0

print("已加载相机内参:")
print("相机内参矩阵:\n", camera_matrix)
print("畸变系数:\n", dist_coeffs.ravel())

# -----------------------------
# 2. 定义 ChArUco 板参数（与标定时一致）
# -----------------------------
squares_x = 8
squares_y = 6
square_length = 0.03
marker_length = 0.0225
dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
params = cv2.aruco.DetectorParameters()
params.adaptiveThreshConstant = 7
params.minMarkerDistanceRate = 0.02
params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
params.cornerRefinementWinSize = 5  # 窗口大小（必须是奇数）
params.cornerRefinementMaxIterations = 30  # 最大迭代次数
params.cornerRefinementMinAccuracy = 0.01  # 最小精度

board = cv2.aruco.CharucoBoard(
    size=(squares_x, squares_y),
    squareLength=square_length,
    markerLength=marker_length,
    dictionary=dictionary
)

# -----------------------------
# 3. 加载图像和对应的机械臂位姿
# -----------------------------
image_files = sorted(glob.glob("identify_calib_board_data/screenshot_*.png"))
print(f"找到 {len(image_files)} 张图像")

# 用于手眼标定的数据
R_target2cam = []  # 标定板到相机的旋转矩阵
t_target2cam = []  # 标定板到相机的平移向量
R_gripper2base = []  # 末端到基座的旋转矩阵
t_gripper2base = []  # 末端到基座的平移向量

valid_indices = []  # 记录有效的图像索引

for i, img_file in enumerate(image_files):
    print(f"\n处理图像 {i+1}/{len(image_files)}: {os.path.basename(img_file)}")
    
    # 加载图像
    img = cv2.imread(img_file)
    if img is None:
        print(f"  警告: 无法加载图像 {img_file}")
        continue
        
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # 可选：对灰度图进行预处理以改善ArUco标记检测
    # 方法1：高斯模糊减少噪声
    #gray = cv2.GaussianBlur(gray, (3, 3), 0)
    
    # 方法2：直方图均衡化增强对比度
    gray = cv2.equalizeHist(gray)
    
    # 方法3：CLAHE (对比度限制自适应直方图均衡化)
    # clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    # gray = clahe.apply(gray)
    
    # 加载对应的机械臂位姿
    pose_file = img_file.replace('screenshot', 'cartesian_pos').replace('.png', '.npy')
    
    if not os.path.exists(pose_file):
        print(f"  警告: 找不到对应的机械臂位姿文件 {pose_file}")
        continue
    
    try:
        # 加载机械臂末端位姿
        # 根据您的描述，end_pose 是机器人工具箱返回的 SE3 实例的 .A 属性（4x4矩阵）
        T_base_end = np.load(pose_file)  # 这应该是 4x4 的齐次变换矩阵
        
        if T_base_end.shape != (4, 4):
            print(f"  警告: 位姿矩阵形状不正确 {T_base_end.shape}，期望 (4, 4)")
            continue
            
        # 从变换矩阵中提取旋转矩阵和平移向量
        R_end = T_base_end[:3, :3]  # 旋转矩阵
        t_end = T_base_end[:3, 3].reshape(3, 1)  # 平移向量
        
        print(f"  机械臂末端位姿加载成功")
        print(f"  位置: {t_end.flatten()}")
        
        # 计算旋转矩阵的行列式，检查是否是有效的旋转矩阵
        det = np.linalg.det(R_end)
        if abs(det - 1.0) > 0.01:
            print(f"  警告: 旋转矩阵行列式不为1 (det={det:.4f})，可能不是有效的旋转矩阵")
            # 进行正交化处理
            U, S, Vt = np.linalg.svd(R_end)
            R_end = U @ Vt
            print(f"  正交化后的行列式: {np.linalg.det(R_end):.6f}")
        
    except Exception as e:
        print(f"  错误: 加载位姿文件时出错 - {e}")
        continue
    
    # 检测标定板
    corners, ids, rejectedImgPoints = cv2.aruco.detectMarkers(gray, dictionary,parameters=params)
    
    if ids is not None and len(ids) > 0:
        print(f"  检测到 {len(ids)} 个标记")
        
        # 插值得到ChArUco角点
        charuco_retval, charuco_corners, charuco_ids = cv2.aruco.interpolateCornersCharuco(
            corners, ids, gray, board
        )
        # 在 interpolateCornersCharuco 成功后加入
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 0.001)
        cv2.cornerSubPix(gray, charuco_corners, (5, 5), (-1, -1), criteria)
        if charuco_retval and charuco_ids is not None and len(charuco_ids) >= 4:
            print(f"  成功插值 {len(charuco_ids)} 个ChArUco角点")
            
            # 估计标定板位姿
            retval, rvec, tvec = cv2.aruco.estimatePoseCharucoBoard(
                charuco_corners, charuco_ids, board,
                camera_matrix, dist_coeffs,
                None, None
            )
            
            if retval:
                # 将旋转向量转换为旋转矩阵
                R_board, _ = cv2.Rodrigues(rvec)
                
                # 存储标定板到相机的变换
                R_target2cam.append(R_board)
                t_target2cam.append(tvec.reshape(3, 1))
                
                # 存储末端到基座的变换
                R_gripper2base.append(R_end)
                t_gripper2base.append(t_end)
                
                valid_indices.append(i)
                
                print(f"  标定板检测成功，位置: {tvec.flatten()}")
            else:
                print(f"  警告: 无法估计标定板位姿")
        else:
            print(f"  警告: ChArUco角点不足")
    else:
        print(f"  警告: 未检测到ArUco标记")

print(f"\n有效数据对数: {len(R_target2cam)}")

# -----------------------------
# 4. 手眼标定
# -----------------------------
if len(R_target2cam) < 3:
    print("错误: 需要至少3组有效数据才能进行手眼标定")
else:
    print("\n正在进行手眼标定...")
    
    # 将列表转换为numpy数组
    R_target2cam_np = np.array(R_target2cam)
    t_target2cam_np = np.array(t_target2cam)
    R_gripper2base_np = np.array(R_gripper2base)
    t_gripper2base_np = np.array(t_gripper2base)
    
    # 打印数据形状检查
    print(f"R_target2cam 形状: {R_target2cam_np.shape}")
    print(f"t_target2cam 形状: {t_target2cam_np.shape}")
    print(f"R_gripper2base 形状: {R_gripper2base_np.shape}")
    print(f"t_gripper2base 形状: {t_gripper2base_np.shape}")
    
    # 尝试不同的手眼标定方法
    methods = {
        'TSAI': cv2.CALIB_HAND_EYE_TSAI,
        'PARK': cv2.CALIB_HAND_EYE_PARK,
        'HORAUD': cv2.CALIB_HAND_EYE_HORAUD,
        'ANDREFF': cv2.CALIB_HAND_EYE_ANDREFF,
        'DANIILIDIS': cv2.CALIB_HAND_EYE_DANIILIDIS
    }
    
    best_error = float('inf')
    best_method = None
    best_R = None
    best_t = None
    
    print("\n尝试不同的手眼标定方法...")
    for method_name, method_code in methods.items():
        try:
            R_end_cam, t_end_cam = cv2.calibrateHandEye(
                R_gripper2base=R_gripper2base_np,
                t_gripper2base=t_gripper2base_np,
                R_target2cam=R_target2cam_np,
                t_target2cam=t_target2cam_np,
                method=method_code
            )
            
            # 计算误差
            errors = []
            for i in range(len(R_target2cam_np)):
                # 计算机械臂末端到基座的变换
                T_base_end_i = np.eye(4)
                T_base_end_i[:3, :3] = R_gripper2base_np[i]
                T_base_end_i[:3, 3] = t_gripper2base_np[i].flatten()
                
                # 计算相机到标定板的变换
                T_cam_board_i = np.eye(4)
                T_cam_board_i[:3, :3] = R_target2cam_np[i]
                T_cam_board_i[:3, 3] = t_target2cam_np[i].flatten()
                
                # 计算机械臂末端到相机的变换
                T_end_cam_i = np.eye(4)
                T_end_cam_i[:3, :3] = R_end_cam
                T_end_cam_i[:3, 3] = t_end_cam.flatten()
                
                # 计算标定板到基座的变换（应该对所有i都相同）
                T_base_board_i = T_base_end_i @ T_end_cam_i @ T_cam_board_i
                
                if i == 0:
                    T_base_board_ref = T_base_board_i
                else:
                    # 计算与参考的误差
                    pos_error = np.linalg.norm(T_base_board_i[:3, 3] - T_base_board_ref[:3, 3])
                    errors.append(pos_error)
            
            avg_error = np.mean(errors) if errors else 0
            print(f"  {method_name}: 平均位置误差 = {avg_error:.6f} m")
            
            if avg_error < best_error:
                best_error = avg_error
                best_method = method_name
                best_R = R_end_cam
                best_t = t_end_cam
                
        except Exception as e:
            print(f"  {method_name}: 失败 - {e}")
    
    if best_R is not None:
        R_end_cam = best_R
        t_end_cam = best_t
        
        print(f"\n=== 手眼标定结果 (使用 {best_method} 方法) ===")
        print("相机相对于机械臂末端的变换: T_end_cam")
        print("旋转矩阵 R_end_cam:")
        print(R_end_cam)
        
        # 将旋转矩阵转换为欧拉角（弧度）和四元数
        r = R.from_matrix(R_end_cam)
        euler_angles = r.as_euler('xyz', degrees=False)
        quaternion = r.as_quat()  # [x, y, z, w]
        
        print(f"欧拉角 (xyz顺序, 弧度): {euler_angles}")
        print(f"欧拉角 (xyz顺序, 度): {np.degrees(euler_angles)}")
        print(f"四元数 (x, y, z, w): {quaternion}")
        
        print("\n平移向量 t_end_cam (米):")
        print(t_end_cam.flatten())
        
        # 计算变换矩阵
        T_end_cam = np.eye(4)
        T_end_cam[:3, :3] = R_end_cam
        T_end_cam[:3, 3] = t_end_cam.flatten()
        
        print("\n齐次变换矩阵 T_end_cam:")
        print(T_end_cam)
        
        # 计算标定板相对于基座的变换（标定板在世界坐标系中的位置）
        print("\n=== 标定板相对于基座的变换 ===")
        
        # 使用第一组数据计算标定板在基座坐标系中的位置
        T_base_end_0 = np.eye(4)
        T_base_end_0[:3, :3] = R_gripper2base_np[0]
        T_base_end_0[:3, 3] = t_gripper2base_np[0].flatten()
        
        T_cam_board_0 = np.eye(4)
        T_cam_board_0[:3, :3] = R_target2cam_np[0]
        T_cam_board_0[:3, 3] = t_target2cam_np[0].flatten()
        
        T_base_board = T_base_end_0 @ T_end_cam @ T_cam_board_0
        
        print("标定板在机械臂基座坐标系中的变换矩阵 T_base_board:")
        print(T_base_board)
        
        # 提取位置和姿态
        board_pos = T_base_board[:3, 3]
        board_rot = R.from_matrix(T_base_board[:3, :3])
        board_euler = board_rot.as_euler('xyz', degrees=True)
        
        print(f"\n标定板位置 (相对于基座): {board_pos}")
        print(f"标定板姿态 (欧拉角, xyz顺序, 度): {board_euler}")
        
        # -----------------------------
        # 5. 验证标定结果
        # -----------------------------
        print("\n=== 标定结果验证 ===")
        print("使用所有数据验证变换一致性...")
        
        position_errors = []
        orientation_errors = []
        
        for i in range(len(R_target2cam_np)):
            T_base_end_i = np.eye(4)
            T_base_end_i[:3, :3] = R_gripper2base_np[i]
            T_base_end_i[:3, 3] = t_gripper2base_np[i].flatten()
            
            T_cam_board_i = np.eye(4)
            T_cam_board_i[:3, :3] = R_target2cam_np[i]
            T_cam_board_i[:3, 3] = t_target2cam_np[i].flatten()
            
            # 预测的标定板位姿
            T_base_board_pred = T_base_end_i @ T_end_cam @ T_cam_board_i
            
            if i == 0:
                T_base_board_ref = T_base_board_pred
            else:
                # 计算位置误差
                pos_error = np.linalg.norm(T_base_board_pred[:3, 3] - T_base_board_ref[:3, 3])
                position_errors.append(pos_error)
                
                # 计算姿态误差（角度差）
                R_pred = T_base_board_pred[:3, :3]
                R_ref = T_base_board_ref[:3, :3]
                R_diff = R_pred @ R_ref.T
                angle_error = np.arccos(np.clip((np.trace(R_diff) - 1) / 2, -1.0, 1.0))
                orientation_errors.append(angle_error)
                
                print(f"  第 {i+1} 组数据: 位置误差 = {pos_error:.6f} m, 姿态误差 = {np.degrees(angle_error):.3f}°")
        
        if position_errors:
            print(f"\n平均位置误差: {np.mean(position_errors):.6f} m")
            print(f"最大位置误差: {np.max(position_errors):.6f} m")
            print(f"平均姿态误差: {np.degrees(np.mean(orientation_errors)):.3f}°")
            print(f"最大姿态误差: {np.degrees(np.max(orientation_errors)):.3f}°")
        
        # -----------------------------
        # 6. 保存标定结果
        # -----------------------------
        np.savez("hand_eye_calibration.npz",
                 R_end_cam=R_end_cam,
                 t_end_cam=t_end_cam,
                 T_end_cam=T_end_cam,
                 euler_angles=euler_angles,
                 quaternion=quaternion,
                 T_base_board=T_base_board,
                 board_position=board_pos,
                 board_orientation=board_euler,
                 camera_matrix=camera_matrix,
                 dist_coeffs=dist_coeffs,
                 valid_indices=valid_indices)
        
        print("\n手眼标定结果已保存到 hand_eye_calibration.npz")
        
        # -----------------------------
        # 7. 生成使用说明
        # -----------------------------
        print("\n=== 使用说明 ===")
        print("1. 相机到机械臂末端的变换矩阵 T_end_cam 可用于:")
        print("   - 将相机坐标系中的点转换到机械臂末端坐标系")
        print("   - 公式: point_end = T_end_cam @ point_cam")
        print()
        print("2. 标定板在基座坐标系中的位置 T_base_board 可用于:")
        print("   - 确定标定板在世界中的固定位置")
        print("   - 后续的视觉引导任务")
        print()
        print("3. 如果要将物体从相机坐标系转换到基座坐标系:")
        print("   T_base_obj = T_base_end @ T_end_cam @ T_cam_obj")
        print("   其中 T_cam_obj 是物体在相机坐标系中的位姿")
        
    else:
        print("错误: 所有手眼标定方法都失败")

# -----------------------------
# 8. 可选：可视化验证
# -----------------------------
def visualize_calibration(img_idx=0):
    """可视化验证手眼标定结果"""
    if img_idx >= len(image_files) or img_idx not in valid_indices:
        print("图像索引无效或未成功标定")
        return
    
    img_file = image_files[img_idx]
    img = cv2.imread(img_file)
    
    # 重新检测标定板
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # 应用可选的预处理
    # gray = cv2.GaussianBlur(gray, (3, 3), 0)
    # clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    # gray = clahe.apply(gray)
    
    corners, ids, rejectedImgPoints = cv2.aruco.detectMarkers(gray, dictionary)
    
    if ids is not None and len(ids) > 0:
        charuco_retval, charuco_corners, charuco_ids = cv2.aruco.interpolateCornersCharuco(
            corners, ids, gray, board
        )
        # 在 interpolateCornersCharuco 成功后加入
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 0.001)
        cv2.cornerSubPix(gray, charuco_corners, (5, 5), (-1, -1), criteria)
        if charuco_retval:
            # 绘制检测到的角点
            img = cv2.aruco.drawDetectedCornersCharuco(img, charuco_corners, charuco_ids)
            
            # 估计并绘制坐标轴
            retval, rvec, tvec = cv2.aruco.estimatePoseCharucoBoard(
                charuco_corners, charuco_ids, board,
                camera_matrix, dist_coeffs,
                None, None
            )
            
            if retval:
                img = cv2.drawFrameAxes(img, camera_matrix, dist_coeffs, rvec, tvec, 0.01)
                
                # 计算并显示标定板在相机中的位置
                distance = np.linalg.norm(tvec)
                cv2.putText(img, f"Distance: {distance:.3f}m", (10, 30),
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                cv2.putText(img, f"Position: {tvec.flatten()}", (10, 70),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                
                # 加载对应的机械臂位姿
                pose_file = img_file.replace('screenshot', 'cartesian_pos').replace('.png', '.npy')
                if os.path.exists(pose_file):
                    T_base_end = np.load(pose_file)
                    pos = T_base_end[:3, 3]
                    cv2.putText(img, f"Robot Pos: {pos}", (10, 110),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
    
    # 显示图像
    cv2.imshow("Calibration Visualization", img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

# 运行可视化（取消注释下面的行）
visualize_calibration(0)
visualize_calibration(1)
visualize_calibration(2)
visualize_calibration(3)
visualize_calibration(4)
visualize_calibration(5)
visualize_calibration(6)
visualize_calibration(7)
print("\n=== 手眼标定完成 ===")