import mujoco
import mujoco.viewer
import time
import numpy as np
import os
from scipy.spatial.transform import Rotation
from rbt_module import RobotController
from actulator_jpos_module import ActuatorControllerJpos
from mujoco_render_module import MujocoRenderer
from opencv_render_module import OpenCVRenderer
from keyboard_controller import KeyboardController
from visual_servo_module import VisualServoController  # 导入视觉伺服模块
from aruco_display_mudule import ArucoDisplayController

def main():
    # 加载Mujoco模型
    model = mujoco.MjModel.from_xml_path('universal_robots_ur5e/scene calib_board.xml')
    data = mujoco.MjData(model)
    
    # 初始化各模块
    robot_controller = RobotController()
    actuator_controller = ActuatorControllerJpos(model, data)
    
    # 设置渲染分辨率
    resolution = (1280, 960)
    
    # 初始化Mujoco渲染器
    mujoco_renderer = MujocoRenderer(model, data, "end_effector_camera", resolution)
    mujoco_renderer.setup_offscreen_rendering()
    
    # 初始化OpenCV渲染器
    opencv_renderer = OpenCVRenderer("End-Effector Camera", resolution)
    
    # 初始化键盘控制器，控制target site
    keyboard_controller = KeyboardController(model, data, "target", step_size=0.01)
    
    # 初始化视觉伺服控制器
    aruco_display_controller = ArucoDisplayController(
        model, data, "end_effector_camera", "target", resolution, lambda_gain=0.03)
    visual_servo_controller = VisualServoController(
        model, data, "end_effector_camera", "target", resolution, lambda_gain=0.03)

    # 打印机器人信息
    robot_controller.print_robot_info()
    
    # 获取site的id
    site_id = model.site('attachment_site').id
    
    # 主仿真循环
    with mujoco.viewer.launch_passive(model, data) as viewer:
        step = 0
        print_interval = 10000  # 大幅减少打印频率
        vs_enabled = False  # 视觉伺服是否启用
        
        show_aruco = False  # 新增：控制是否显示ArUco检测结果
        
        print("主仿真窗口和末端相机窗口已启动")
        print("主窗口: 显示整个场景")
        print("小窗口: 显示末端执行器相机视角")
        print("按 'ESC' 键关闭程序")
        print("按 's' 键保存当前图像")
        print("按 'v' 键切换ArUco检测显示")
        print("按 't' 键设置当前位置为目标位置")
        
        # 初始为自由视角
        viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        count=0
        count_show=0
        while viewer.is_running() and mujoco_renderer.is_window_open():
            mujoco.mj_step(model, data)
            
            # 获取关节状态
            state = actuator_controller.get_joint_states(site_id)
            
            # 使用rtb获取当前末端位姿
            end_pose = robot_controller.get_forward_kinematics(state['joint_angles'])
            
            # 每隔100步打印一次状态信息
            if step % print_interval == 0:
                actuator_controller.print_joint_states(state, step)
                # print(f"末端位姿: {np.round(end_pose, 5)}")
            
            # ---------- 渲染流程 ----------
            # 1. 使用Mujoco渲染图像
            rgb_image = mujoco_renderer.render_image()
            
            # 2. 使用视觉伺服控制器处理图像和控制
            if vs_enabled:
                # 计算视觉伺服控制指令
                joint_velocities = visual_servo_controller.process_visual_servo(
                    robot_controller, state['joint_angles'], rgb_image  # 添加图像参数
                )
                
                if joint_velocities is not None:
                    # 将关节速度转换为执行器控制值
                    actuator_names = [
                        'shoulder_pan_vel_init',
                        'shoulder_lift_vel_init',
                        'elbow_vel_init',
                        'wrist_1_vel_init',
                        'wrist_2_vel_init',
                        'wrist_3_vel_init'
                    ]
                    
                    for i, name in enumerate(actuator_names):
                        data.actuator(name).ctrl = joint_velocities[i]
            
            # 3. 在图像上绘制特征点
            image_with_features = visual_servo_controller.draw_feature_points(rgb_image)
            # 4. 如果启用ArUco检测，则检测并显示标记
            if show_aruco:
                image_with_aruco, marker_poses = aruco_display_controller.detect_aruco_markers(
                    image_with_features, draw_axes=True
                )
                display_image = image_with_aruco
                print("检测到ArUco标记:", marker_poses)
            else:
                display_image = image_with_features
                #print("未检测到ArUco标记")
            
            # 4. 使用OpenCV显示图像
            key_pressed = opencv_renderer.show_image(display_image)
           
            # 5. 处理键盘输入
            if key_pressed == 27:  # ESC键
                print("程序退出...")
                break
            elif key_pressed == ord('v'):  # 'v'键切换ArUco检测显示
                show_aruco = not show_aruco
                status = "启用" if show_aruco else "禁用"
                print(f"ArUco检测显示已{status}")
            elif key_pressed == ord('s'):  # 's'键保存截图
                ## 保存当前图像 到identify_calib_board_data文件夹
                count=count+1
                # 先删除旧文件
                
                # 要删除的文件列表
                files_to_remove = [
                    f"identify_calib_board_data/screenshot_{count}.png",
                    f"identify_calib_board_data/joint_angles_{count}.npy",
                    f"identify_calib_board_data/cartesian_pos_{count}.npy"
                ]
                # 删除旧文件
                for file_path in files_to_remove:
                    if os.path.exists(file_path):
                        os.remove(file_path)
                
                # 保存新的文件
                opencv_renderer.capture_screenshot(image_with_features, files_to_remove[0])
                np.save(files_to_remove[1], state['joint_angles'])
                np.save(files_to_remove[2], end_pose)
                opencv_renderer.capture_screenshot(image_with_features, f"identify_calib_board_data/screenshot_{count}.png")
                ##记录当前的关节角度
                current_joint_angles = state['joint_angles']
                ## 保存当前的关节角度 到identify_calib_board_data文件夹
                np.save(f"identify_calib_board_data/joint_angles_{count}.npy", current_joint_angles)
                ## 保存当前的笛卡尔位置 到identify_calib_board_data文件夹
                np.save(f"identify_calib_board_data/cartesian_pos_{count}.npy", end_pose)
            elif key_pressed == ord('r'):  # 'r'读取所记录的关节角度并控制机器人
                count_show=count_show+1
                ## 读取最新的关节角度
                latest_joint_angles = np.load(f"identify_calib_board_data/joint_angles_{count_show}.npy")
                ## 控制机器人到最新的关节角度
                actuator_controller.set_all_joint_position(latest_joint_angles)
                ## 等待机器人到达目标位置
                #robot_controller.wait_until_reached(latest_joint_angles)
            elif key_pressed == ord('t'):  # 't'键设置当前位置为目标位置
                points, _ = visual_servo_controller.get_feature_points(rgb_image)  # 传递图像参数
                visual_servo_controller.set_desired_features(points)
                print(f"已设置新的目标特征点")
            else:
                # 让键盘控制器处理其他按键
                keyboard_controller.process_key_input(key_pressed)
            
            viewer.sync()
            time.sleep(0.01)
            step += 1
    
    # 清理资源
    opencv_renderer.cleanup()
    mujoco_renderer.cleanup()
    print("程序结束")

if __name__ == "__main__":
    main()