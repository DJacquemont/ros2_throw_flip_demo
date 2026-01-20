#!/usr/bin/env python3

import math
import numpy as np
import rclpy                                    # ROS2: use rclpy instead of rospy
from rclpy.node import Node                     # ROS2: Node class
# import rospkg

import time
import copy

from throw_flip_demo_interfaces.srv import SetTarget
from throw_flip_demo_interfaces.msg import StampedJointState, Trajectory
from geometry_msgs.msg import PointStamped
from sensor_msgs.msg import JointState, Joy
from std_msgs.msg import String
from std_srvs.srv import Trigger

# import state_representation as sr
from .robot_utils import RobotUtils
from .class_throwing_controller import NB_JOINTS

import pinocchio as pin
# import cvxpy as cp

NB_JOINTS = 6

class ThrowingOptimiserMod(Node):               # ROS2: Inherit from Node
    def __init__(self):
        super().__init__('throwing_optimiser_mod')   # ROS2: init Node

        self.fsm_state = "IDLE"

        # Load and prepare large tensor offline
        # rospack = rospkg.RosPack()
        # project_path = rospack.get_path('panda_thrower')
        # self.robot_path = project_path + "/robot_data/fixed_base_panda_robotiq_5_joint_dense_1_dataset_15"

        # self.robot_state = sr.JointState("robot_state", NB_JOINTS)
        self.planner_target = JointState()
        self.planner_target.name = ['joint0', 'joint1', 'joint2', 'joint3', 'joint4', 'joint5']

        self.box_position = np.ones(3) * np.inf

        # Utility class
        self.robot_utils = RobotUtils()
        self.robot_utils.margin_position = 0.95
        self.robot_utils.margin_velocity = 1.5
        self.robot_utils.margin_acceleration = 0.95

        self.q_target = 0.5 * (self.robot_utils.max_position + self.robot_utils.min_position)
        self.qdot_target = np.zeros(NB_JOINTS)
        self.time_throw = np.inf

        # ROS2: Create subscriptions/publishers/clients
        # self.robot_state_sub = self.create_subscription(
        #     StampedJointState, 'robot_state', self.state_callback, 1)
        self.robot_fsm_sub = self.create_subscription(
            String, 'fsm_state', self.fsm_callback, 1)
        self.exp_command_sub = self.create_subscription(
            PointStamped, 'exp_command', self.command_callback, 1)
        self.create_subscription(Trajectory, 'joint_trajectory', self.planner_callback, 1)
        self.create_subscription(Joy, "/bluetooth_teleop/joy", self.joy_callback, 1)

        self.set_target_client = self.create_client(SetTarget, 'set_target')
        self.reset_client = self.create_client(Trigger, 'reset_app')

        self.target_publisher = self.create_publisher(JointState, 'target_state', 1)
        self.velocity_throw = 4.9

    ## ---- ROS callbacks ---- ##
    # def state_callback(self, robot_state):
    #     self.robot_state.set_positions(robot_state.joint_state.position)
    #     self.robot_state.set_velocities(robot_state.joint_state.velocity)

    def fsm_callback(self, fsm_message):
        self.fsm_state = fsm_message.data
        if self.fsm_state == "IDLE":
            self.box_position = np.ones(3) * np.inf
            
    def joy_callback(self, msg):
        if msg.buttons[1] == 1:
            self.velocity_throw = 3.3
            self.get_logger().info(f"Speed set: 3.3")
        if msg.buttons[2] == 1:
            self.velocity_throw = 4.9
            self.get_logger().info(f"Speed set: 4.9")

    def planner_callback(self, motion):
        time_traj = []
        for point in motion.trajectory:
            # ROS2: use builtin_interfaces Time seconds_nanoseconds
            t = point.header.stamp.sec + point.header.stamp.nanosec * 1e-9
            time_traj.append(t)
        self.time_throw = time_traj[-1]

    def request_new_target(self, q_desired, q_dot_desired, q_dot_dot_desired):
        # ROS2: use self.get_clock().now().to_msg()
        self.planner_target.header.stamp = self.get_clock().now().to_msg()
        self.planner_target.position = q_desired.tolist()
        self.planner_target.velocity = q_dot_desired.tolist()
        self.planner_target.effort = q_dot_dot_desired.tolist()

        if not self.set_target_client.wait_for_service(timeout_sec=2.0):
            self.get_logger().error("Service set_target not available!")
            return

        req = SetTarget.Request()
        req.target_state = self.planner_target
        req.margin_position = self.robot_utils.margin_position
        req.margin_velocity = self.robot_utils.margin_velocity
        req.margin_acceleration = self.robot_utils.margin_acceleration

        future = self.set_target_client.call_async(req)
        future.add_done_callback(self._target_response_callback)
        # rclpy.spin_until_future_complete(self, future)
        # check_flag = future.result()

    def _target_response_callback(self, future):
        check_flag = future.result()
        if check_flag is None or check_flag.status != "OK":
            raise RuntimeError("Target error: ", getattr(check_flag, "status", "Unknown"))

    def send_target(self, q_desired, q_dot_desired, q_dot_dot_desired):
        self.planner_target.position = q_desired.tolist()
        self.planner_target.velocity = q_dot_desired.tolist()
        self.planner_target.effort = q_dot_dot_desired.tolist()
        self.target_publisher.publish(self.planner_target)

    def command_callback(self, command):
        self.get_logger().info(f"command received: {command.point}")
        if self.fsm_state in ["IDLE_THROWING", "THROWING"]:
            # qd = np.array([0.0, 0.792419048, -0.9453, 0.0, 1.71886364, 0.0])
            # qd = np.array([0.0, 0.32, 0.99, 0, 1.16, -np.pi])
            # qd = np.array([0, 0.32, 0.99, 0, 1.16, -np.pi])
            
            # self.qThrow = np.array([0, 1.35, 0.89, 0, 0.1, 3.14])
            # self.qThrow_dot = 0.1 * np.array([0, -3.84, -7.78, 0, -5.25, 0])
            
            qd = np.array([0., 0.61086524, 1.30899694, 0., 0.52359878, np.pi])
            # qd = np.array([0., 1.02, 0.65, 0., 0.52359878, np.pi])
            # qd = np.array([0, 1.35, 0.89, 0, 0.1, 3.14])
            # velocity_throw = 0.6
            # velocity_throw = 3.2
            # velocity_throw = 4.9
            # velocity_throw = 3.3
            # velocity_throw = 5
            # velocity_throw = 3.0
            # velocity_throw = 2.0
            # p_dot = np.array([-1, 0, 1])
            theta = np.radians(45)
            # theta = np.radians(40)
            p_dot = np.array([-np.cos(theta), 0, np.sin(theta)])
            p_dot = self.velocity_throw *(p_dot / np.linalg.norm(p_dot))
            qd_dot = self.robot_utils.inverse_velocity(qd, p_dot, None)
            # qd_dot = 0.5 * np.array([0, -3.84, -7.78, 0, -5.25, 0])
            # qd_dot = 0.4 * np.array([0, -3.84, -7.78, 0, -5.25, 0])
            qd_dotdot = qd_dot * 0.5
            self.get_logger().info(f"qd: {qd}")
            self.get_logger().info(f"qd_dot: {qd_dot}")
            
            # qd = np.array([2*np.pi*REAL_ARM, 0.239, 1.269, 0.05, 1.205, np.pi])
            # qd_dot = np.array([0.0, -0.242806452, 1.91372841, 0.0, 2.31849416, 0.0])
            # qd_dotdot = np.array([0.0, 2.70510605, -3.12763273, 0.0, -2.82468418, 0.0]) * 0.5 # Not in use
            # qd_dotdot = np.array([0.0, 1.658, -4.819, 0.0, -3.806, 0.0]) * 0.5
            # self.robot_utils.margin_acceleration = 0.4

            # delta_pitch_per_joint = command.point.x / 3.0
            # qd[1] -= delta_pitch_per_joint
            # qd[3] += delta_pitch_per_joint
            # qd[5] += delta_pitch_per_joint
            # qd_dot *= command.point.y

            self.q_target = qd
            self.qdot_target = qd_dot
            self.qdotdot_target = qd_dotdot

            self.request_new_target(qd, qd_dot, qd_dotdot)
            self.send_target(self.q_target, self.qdot_target, self.qdotdot_target)

    def get_nominal_landing_position_projectile(self, qd, qd_dot, target_height):
        _, AE = self.robot_utils.forward_kinematic(qd)
        eef_twist = self.robot_utils.forward_velocity(qd, qd_dot)
        eef_velo = eef_twist[:3]
        eef_velo_dir_2d = eef_velo[:2] / np.linalg.norm(eef_velo[:2])
        rd_dot = np.linalg.norm(eef_velo[:2])
        zd_dot = eef_velo[2]
        delta_Z = AE[2] - target_height
        flying_time = (zd_dot + np.sqrt(zd_dot**2 + 2.0 * 9.81 * delta_Z)) / 9.81
        throwing_distance = rd_dot * flying_time
        horizontal_landing_position = AE[:2] + eef_velo_dir_2d * throwing_distance
        return np.array([horizontal_landing_position[0], horizontal_landing_position[1], target_height])

    def update_joint_velocity_given_target_position(self, qd, qd_dot, target_r, target_height):
        _, AE = self.robot_utils.forward_kinematic(qd)
        eef_twist = self.robot_utils.forward_velocity(qd, qd_dot)
        eef_velo = eef_twist[:3]
        assert AE[1] < 1e-5
        assert eef_velo[1] < 1e-5
        rd_dot = np.linalg.norm(eef_velo[:2])
        zd_dot = eef_velo[2]
        delta_Z = AE[2] - target_height
        flying_range = target_r - AE[0]
        pitch_angle = np.arctan2(zd_dot, rd_dot)
        v0 = np.sqrt((flying_range**2 * 9.81) /
                     (flying_range * np.sin(2.0 * pitch_angle) + 2.0 * delta_Z * (np.cos(pitch_angle))**2))
        return qd_dot * (v0 / np.linalg.norm(eef_velo))

    def get_full_throwing_config_forward(self, q, qdot, query_position):
        _, AE = self.robot_utils.forward_kinematic(q)
        box_position = query_position
        q[-1], _ = self.get_gripper_angle(q, qdot)
        return [q, None, None, qdot, None, None, AE, box_position]
    
    
    
def main(args=None):
    rclpy.init(args=args)
    node = ThrowingOptimiserMod()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()