"""
GH1_14 机械臂控制器 - 基于 ROS2 Float64MultiArray 消息

此控制器使用 Unitree SDK2 通过 DDS 协议直接与 ROS2 通信，
无需 rclpy，不依赖 ROS2 环境，不与 conda 冲突。

核心原理:
- ROS2底层使用DDS (CycloneDDS/FastDDS等)
- 如果Domain ID和Topic名称匹配，可以直接通信
- 订阅 rt/joint_states 获取当前关节状态
- 发布到 rt/left_arm/left_joint_command 和 rt/right_arm/right_joint_command 控制机械臂

前提条件:
1. ROS2使用CycloneDDS作为RMW实现
2. Domain ID必须与ROS2一致 (通常是0)
3. Topic名称必须是 /joint_states, /left_arm/left_joint_command, /right_arm/right_joint_command
"""

import time
import threading
import numpy as np
import logging

logger = logging.getLogger(__name__)

from unitree_sdk2py.core.channel import ChannelSubscriber, ChannelPublisher, ChannelFactoryInitialize
from unitree_sdk2py.idl.sensor_msgs.msg.dds_ import JointState_
from unitree_sdk2py.idl.std_msgs.msg.dds_ import Float64MultiArray_, MultiArrayLayout_, MultiArrayDimension_
from unitree_sdk2py.idl.default import sensor_msgs_msg_dds__JointState_, std_msgs_msg_dds__Float64MultiArray_
from cyclonedds.qos import Qos, Policy
from cyclonedds.util import duration


def create_reliable_qos() -> Qos:
    """创建RELIABLE QoS配置，匹配joint_state_broadcaster的发布者"""
    qos = Qos(
        Policy.Reliability.Reliable(max_blocking_time=duration(seconds=1)),
        Policy.History.KeepLast(depth=5),
        Policy.Durability.Volatile
    )
    return qos


class GH1_14_ArmController:
    """
    GH1_14 机械臂控制器
    
    控制左右臂共14个关节（每臂7个关节）
    通过 Float64MultiArray 消息类型进行通信
    """
    
    def __init__(self, simulation_mode=False):
        logger.info("Initialize GH1_14_ArmController...")
        
        self.simulation_mode = simulation_mode
        self.num_joints_per_arm = 7
        self.num_total_joints = 14  # 左右臂共14个关节
        
        # 目标关节位置和力矩
        self.q_target = np.zeros(self.num_total_joints)
        self.tauff_target = np.zeros(self.num_total_joints)
        
        # 当前关节状态
        self.current_joint_states = None
        self.joint_states_lock = threading.Lock()
        
        # 控制参数
        self.control_dt = 1.0 / 250.0  # 250Hz 控制频率
        self._speed_gradual_max = False
        self._gradual_start_time = None
        self._gradual_time = None
        
        # 初始化 DDS 发布者
        self.left_arm_publisher = ChannelPublisher("rt/left_arm/left_joint_command", Float64MultiArray_)
        self.right_arm_publisher = ChannelPublisher("rt/right_arm/right_joint_command", Float64MultiArray_)
        self.left_arm_publisher.Init()
        self.right_arm_publisher.Init()
        logger.info("✓ 成功创建左右臂发布者")
        
        # 初始化 DDS 订阅者
        qos = create_reliable_qos()
        try:
            from unitree_sdk2py.core.channel import ChannelFactory
            factory = ChannelFactory()
            self.joint_states_channel = factory.CreateChannel("rt/joint_states", JointState_)
            self.joint_states_channel.SetReader(qos, handler=None, queueLen=10)
            logger.info("✓ 成功订阅 joint_states topic (QoS: RELIABLE)")
        except Exception as e:
            logger.error(f"✗ 订阅 joint_states 失败: {e}")
            raise
        
        # 启动订阅线程
        self.subscribe_thread = threading.Thread(target=self._subscribe_joint_states)
        self.subscribe_thread.daemon = True
        self.subscribe_thread.start()
        
        # 等待接收到初始关节状态
        max_wait_time = 5.0
        start_wait = time.time()
        while self.current_joint_states is None and (time.time() - start_wait) < max_wait_time:
            time.sleep(0.1)
            logger.warning("[GH1_14_ArmController] 等待接收关节状态数据...")
        
        if self.current_joint_states is None:
            logger.error("[GH1_14_ArmController] 超时：未能接收到关节状态数据")
            raise TimeoutError("Failed to receive joint states")
        
        logger.info("[GH1_14_ArmController] 成功接收关节状态数据")
        
        # 获取初始关节位置
        self.initial_q = self.get_current_dual_arm_q()
        logger.info(f"初始关节位置:\n{self.initial_q}")
        
        # 启动控制线程
        self.publish_thread = threading.Thread(target=self._publish_control_commands)
        self.ctrl_lock = threading.Lock()
        self.publish_thread.daemon = True
        self.publish_thread.start()
        
        logger.info("✓ GH1_14_ArmController 初始化完成!")
    
    def _subscribe_joint_states(self):
        """订阅关节状态数据的后台线程"""
        while True:
            try:
                msg = self.joint_states_channel.Read()
                if msg is not None:
                    with self.joint_states_lock:
                        self.current_joint_states = msg
            except Exception as e:
                logger.error(f"[GH1_14_ArmController] 订阅线程错误: {e}")
                time.sleep(0.1)
    
    def _create_float64_multiarray(self, joint_positions: list) -> Float64MultiArray_:
        """
        创建 Float64MultiArray 消息
        
        Args:
            joint_positions: 关节位置列表 (弧度)
        
        Returns:
            Float64MultiArray_ 消息对象
        """
        msg = std_msgs_msg_dds__Float64MultiArray_()
        
        # 设置 layout 信息
        dim = MultiArrayDimension_(
            label="joint",
            size=len(joint_positions),
            stride=len(joint_positions)
        )
        
        msg.layout.dim = [dim]
        msg.layout.data_offset = 0
        msg.data = joint_positions
        
        return msg
    
    def _publish_control_commands(self):
        """发布控制命令的后台线程"""
        while True:
            try:
                with self.ctrl_lock:
                    q_target_copy = self.q_target.copy()
                    tauff_target_copy = self.tauff_target.copy()
                
                # 分离左右臂数据
                left_arm_positions = q_target_copy[:7].tolist()
                right_arm_positions = q_target_copy[7:].tolist()
                
                # 创建并发布左臂命令
                left_msg = self._create_float64_multiarray(left_arm_positions)
                self.left_arm_publisher.Write(left_msg, 0.5)
                
                # 创建并发布右臂命令
                right_msg = self._create_float64_multiarray(right_arm_positions)
                self.right_arm_publisher.Write(right_msg, 0.5)
                
                # 控制发布频率
                time.sleep(self.control_dt)
                
            except Exception as e:
                logger.error(f"[GH1_14_ArmController] 发布线程错误: {e}")
                time.sleep(0.1)
    
    def speed_gradual_max(self, t=5.0):
        """
        逐渐增加速度限制到最大值
        
        Args:
            t: 渐变时间（秒）
        """
        logger.info(f"GH1_14_ArmController: 开始速度渐变 ({t}秒)")
        self._speed_gradual_max = True
        self._gradual_start_time = time.time()
        self._gradual_time = t
    
    def get_current_motor_q(self):
        """
        获取所有电机的当前位置
        
        Returns:
            numpy array: 所有关节位置（如果只有手臂数据，则返回手臂数据）
        """
        with self.joint_states_lock:
            if self.current_joint_states is None:
                return np.zeros(35)  # 返回默认值
            
            positions = np.array(self.current_joint_states.position)
            return positions
    
    def get_current_dual_arm_q(self):
        """
        获取当前双臂关节位置
        
        Returns:
            numpy array: 14个关节位置（左臂7个 + 右臂7个），单位为弧度
                        顺序: [left_joint1, left_joint2, ..., left_joint7, 
                              right_joint1, right_joint2, ..., right_joint7]
        """
        with self.joint_states_lock:
            if self.current_joint_states is None:
                logger.warning("[GH1_14_ArmController] 关节状态尚未更新，返回零值")
                return np.zeros(self.num_total_joints)
            
            joint_names = self.current_joint_states.name
            positions = self.current_joint_states.position
            
            # 创建名称到位置的映射字典，并转换为弧度（除以 10000）
            name_to_position = {}
            for i, name in enumerate(joint_names):
                if i < len(positions):
                    # 转换公式: motor_value / 10000 = radians
                    name_to_position[name] = positions[i] / 10000.0
            
            # 按照固定顺序提取左右臂关节位置
            left_arm_q = []
            right_arm_q = []
            
            for i in range(1, 8):  # joint1 to joint7
                left_name = f"left_joint{i}"
                right_name = f"right_joint{i}"
                
                left_arm_q.append(name_to_position.get(left_name, 0.0))
                right_arm_q.append(name_to_position.get(right_name, 0.0))
            
            return np.array(left_arm_q + right_arm_q)
    
    def get_current_dual_arm_dq(self):
        """
        获取当前双臂关节速度
        
        Returns:
            numpy array: 14个关节速度（左臂7个 + 右臂7个）
                        顺序: [left_joint1, left_joint2, ..., left_joint7, 
                              right_joint1, right_joint2, ..., right_joint7]
        """
        with self.joint_states_lock:
            if self.current_joint_states is None:
                logger.warning("[GH1_14_ArmController] 关节状态尚未更新，返回零值")
                return np.zeros(self.num_total_joints)
            
            joint_names = self.current_joint_states.name
            velocities = self.current_joint_states.velocity
            
            # 创建名称到速度的映射字典
            name_to_velocity = {}
            for i, name in enumerate(joint_names):
                if i < len(velocities):
                    # 处理 NaN 值
                    vel = velocities[i]
                    if np.isnan(vel):
                        vel = 0.0
                    name_to_velocity[name] = vel
            
            # 按照固定顺序提取左右臂关节速度
            left_arm_dq = []
            right_arm_dq = []
            
            for i in range(1, 8):  # joint1 to joint7
                left_name = f"left_joint{i}"
                right_name = f"right_joint{i}"
                
                left_arm_dq.append(name_to_velocity.get(left_name, 0.0))
                right_arm_dq.append(name_to_velocity.get(right_name, 0.0))
            
            return np.array(left_arm_dq + right_arm_dq)
    
    def ctrl_dual_arm(self, q_target, tauff_target):
        """
        控制双臂
        
        Args:
            q_target: 目标关节位置 (14维数组)
            tauff_target: 目标关节力矩 (14维数组，目前未使用)
        """
        with self.ctrl_lock:
            self.q_target = np.array(q_target).copy()
            self.tauff_target = np.array(tauff_target).copy()
    
    def ctrl_dual_arm_go_home(self):
        """控制双臂回到初始位置"""
        logger.info("[GH1_14_ArmController] 回到初始位置...")
        self.ctrl_dual_arm(self.initial_q, np.zeros(self.num_total_joints))
        time.sleep(2.0)  # 等待到达目标位置
        logger.info("[GH1_14_ArmController] 已回到初始位置")
    
    def close(self):
        """关闭控制器，清理资源"""
        logger.info("[GH1_14_ArmController] 关闭控制器...")
        try:
            # Unitree SDK2 的 Channel 可能不需要显式关闭
            # 这里只是记录日志，实际清理由 Python GC 处理
            logger.info("[GH1_14_ArmController] 控制器已关闭")
        except Exception as e:
            logger.error(f"[GH1_14_ArmController] 关闭时出错: {e}")
