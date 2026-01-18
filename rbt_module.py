import numpy as np
import roboticstoolbox as rtb

class RobotController:
    def __init__(self):
        """初始化UR5e机器人模型"""
        # 创建UR5e的DHRobot模型
        L1 = rtb.RevoluteMDH(d=0.163, a=0, alpha=0)
        L2 = rtb.RevoluteMDH(d=0, a=0, alpha=-np.pi/2)
        L3 = rtb.RevoluteMDH(d=0.0, a=0.425, alpha=0)
        L4 = rtb.RevoluteMDH(d=0.134, a=0.392, alpha=0)
        L5 = rtb.RevoluteMDH(d=0.1, a=0, alpha=-np.pi/2)
        L6 = rtb.RevoluteMDH(d=0.1, a=0, alpha=np.pi/2,offset=np.pi)
        #注意因为避免后续的图像雅可比得到的是相机坐标系的速度，再转换到末端速度，将末端速度通过雅可比转换到关节测
        #所以这里建立机器人坐标系时，就直接将末端建立到与相机坐标系对齐，那么末端执行器的速度就是相机坐标系的速度
        
        # 构建UR5e机器人模型
        self.robot = rtb.DHRobot([L1, L2, L3, L4, L5, L6], name='UR5e')
        
        # 获取模型信息
        self.num_joints = self.robot.n
        self.joint_names = self.robot.name
        
    def get_forward_kinematics(self, joint_angles):
        """计算正向运动学"""
        return self.robot.fkine(joint_angles)
    
    def get_jacobian(self, joint_angles):
        """计算雅可比矩阵"""
        return self.robot.jacobe(joint_angles)
    
    def get_robot_info(self):
        """返回机器人信息"""
        return {
            "name": self.robot.name,
            "num_joints": self.num_joints,
            "joint_names": self.joint_names
        }
    
    def print_robot_info(self):
        """打印机器人信息"""
        print(self.robot)

    def Rotz(self, theta):
        """
        计算绕z轴的旋转矩阵
        
        参数:
        - theta: 旋转角度 (弧度)
        
        返回:
        - R: 3x3 旋转矩阵
        """
        R = np.array([
            [np.cos(theta), -np.sin(theta), 0],
            [np.sin(theta), np.cos(theta), 0],
            [0, 0, 1]
        ])
        return R
