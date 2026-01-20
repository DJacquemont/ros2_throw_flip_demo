import time
import threading
import copy
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, QoSReliabilityPolicy
import numpy as np
import scipy.interpolate
import math

from scipy.spatial.transform import Rotation as R
from throw_flip_demo.robot_utils import RobotUtils

from throw_flip_demo_interfaces.msg import StampedJointState, BoolStamped, Int32Stamped
from throw_flip_demo_interfaces.srv import SetTarget
from std_srvs.srv import Trigger
from std_msgs.msg import String, Float32MultiArray, Float64MultiArray, Header
from geometry_msgs.msg import PointStamped, Point, PoseStamped, Twist
from sensor_msgs.msg import JointState, Joy
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
from controller_manager_msgs.srv import SwitchController
from rclpy.duration import Duration

from throw_flip_demo.ruckig_controller import Ruckig_controller

from throw_flip_demo.onrobot_gripper import TwoFG7

from Robotiq2F85Driver.Robotiq2F85Driver import Robotiq2F85Driver

NB_JOINTS = 6

class JointStateData:
    def __init__(self):
        self._names = None
        self._positions = None
        self._velocities = None
        self._efforts = None
        
    def get_names(self):
        return self._names
    
    def get_positions(self):
        return self._positions
    
    def get_velocities(self):
        return self._velocities
    
    def get_torques(self):
        return self._efforts
    
    def set_positions(self, pos):
        self._positions=pos

    def set_velocities(self, vel):
        self._velocities=vel
        
    def set_torques(self, tor):
        self._efforts = tor

    def update_state(self, msg):
        self._names = msg.name
        self._positions = np.array(msg.position)
        self._velocities = np.array(msg.velocity)
        self._efforts = np.array(msg.effort)

class RobotState:
    def __init__(self):
        self.joint_state = JointStateData()

class ThrowingController(Node):    

    def __init__(self, obj_com, run_fsm):
        super().__init__("throwing_controller")

        self.obj_com = obj_com
        self.run_fsm = run_fsm
        self.free_flight = False
        self.flight_traj = []
        self.robot_state = RobotState()
        self.rosdelay = rclpy.duration.Duration(seconds=0.3)
        self.throw_target = JointStateData()
        self.joint_state_received = False
        self.time_closing = 0
        
        # Create publishers
        self.robot_state_pub = self.create_publisher(StampedJointState, 'robot_state', 1)
        self.fsm_state_pub = self.create_publisher(String, 'fsm_state', 1)
        self.real_traj_pub = self.create_publisher(StampedJointState, 'real_trajectory', 1)
        self.controller_command_pub = self.create_publisher(StampedJointState, 'controller_command', 1)
        self.controller_torque_pub = self.create_publisher(StampedJointState, 'controller_torque', 1)
        self.commands_effort_controller = self.create_publisher(Float64MultiArray, '/effort_controller/commands', 1)
        # self.controller_gain_pub = self.create_publisher(StampedJointState, 'controller_gain', 1)
        self.exp_command_pub = self.create_publisher(PointStamped, 'exp_command', 1)
        self.infos_pub = self.create_publisher(Float32MultiArray, 'infos', 1)
        self.pub_traj = self.create_publisher(JointTrajectory, '/joint_trajectory_controller/joint_trajectory', 1)
        self.open_gripper_pub = self.create_publisher(BoolStamped, '/debug/open_gripper', 1)
        self.traj_state_pub = self.create_publisher(Int32Stamped, '/debug/trajectory_state', 1)
        
        self.ridgeback_cmd_vel = self.create_publisher(Twist, '/ridgeback_velocity_controller/cmd_vel', 1)
        self.ridgeback_max_speed = 0.5
        
        # Create subscribers
        self.create_subscription(JointState, "joint_states", self.joint_state_callback, 1)
        # self.create_subscription(PointStamped, 'box_position', self.box_callback, 1)
        self.create_subscription(JointState, "target_state", self.optimiser_callback, 1)
        
        qos_profile = QoSProfile(depth=10, reliability=QoSReliabilityPolicy.BEST_EFFORT)
        self.create_subscription(PoseStamped, "com_bar/pose_from_dynaarm", self.object_callback, qos_profile)
        self.create_subscription(PoseStamped, "darko_target_box/pose_from_dynaarm", self.target_callback, qos_profile)
        self.create_subscription(Joy, "/bluetooth_teleop/joy", self.joy_callback, 1)
        self.gripper_state_open = True
        
        # Create services
        self.create_service(Trigger, 'reset_app', self.reset_callback)
        self.create_service(SetTarget, "set_target", self.set_throwing_target)
        self.switch_client = self.create_client(SwitchController, '/controller_manager/switch_controller')
        while not self.switch_client.wait_for_service(timeout_sec=1.0):
            self.get_logger().info("Waiting for switch_controller service...")

        # Utility class for robot kinematic
        # self.robot_utils = RobotUtils(margin_position=1.0, margin_velocity=1.0, margin_acceleration=0.95, margin_torque=0.9, margin_jerk=0.9)
        # self.robot_utils = RobotUtils(margin_position=1.0, margin_velocity=1.0, margin_acceleration=0.9, margin_torque=0.9, margin_jerk=0.9)
        self.robot_utils = RobotUtils(margin_position=1.0, margin_velocity=1.0, margin_acceleration=1.0, margin_torque=1.0, margin_jerk=1.0)
        self.rck = Ruckig_controller(self.robot_utils)
        # self.robot_utils.q_center = 0.5*(self.robot_utils.max_position+self.robot_utils.min_position)
        
        self.robot_utils.q_center = np.array([0., -1.54, 2.03, 0, 1.16, np.pi])
        #min = np.array([-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973])
        #max = np.array([ 2.8973,  1.7628,  2.8973, -0.0698,  2.8973,  3.7525,  2.8973])

        
        self.q0 = self.robot_utils.q_center
        self.q0_dot = np.zeros(6)
        # rotation = R.from_euler('xyz', [-183, 0, 180/2], degrees=True).as_matrix() #XYZ rotation angles
        # translation = np.array([0.39, 0.405, 0.252])
        # self.q_grasping = self.robot_utils.inverse_kinematics(rotation, translation, self.q0)
        # self.q_grasping = np.array([2*np.pi-1.48, -0.23, 2.52, 0.0, -0.95, np.pi])
        # self.q_grasping = np.array([1.506+2*np.pi*REAL_ARM, -0.285, 2.130, 0.004, 1.255, 3.054])
        # self.q_grasping = np.array([2*np.pi*REAL_ARM, -0.287, 2.153, 0.035, 1.206, 3.101])
        # self.q_grasping = np.array([1.490, -0.215, 2.200, 0.077, 1.125, 3.100]) # mock item
        self.q_grasping = np.array([1.523, -0.243, 2.105, 0.054, 1.251, 3.027]) # real item
        
        self.time_init = None

        # Commands from throwing optimiser
        self.optimiser_pos = np.zeros(NB_JOINTS)
        self.optimiser_vel = np.zeros(NB_JOINTS)
        self.optimiser_acc = np.zeros(NB_JOINTS)

        # Init reference trajectories
        # self.f_position_trajectory = lambda t : np.zeros(NB_JOINTS)
        # self.f_velocity_trajectory = lambda t : np.zeros(NB_JOINTS)
        # self.f_acceleration_trajectory = lambda t : np.zeros(NB_JOINTS)
        
        self.gripper_activate=True
        self.move_base = False
        tty_device = '/dev/ttyUSB3'
        try:
            self.gripper_control = Robotiq2F85Driver(serial_number='FT89FKDO', tty_device=tty_device, debug=False)
            self.gripper_control.reset()
            self.gripper_activate = True
            self.get_logger().info("Gripper connected!")
        except Exception as e:
            self.gripper_activate = False
            self.get_logger().error(f"Gripper NOT connected! Error: {e}")
        
        
            
        # ip = "192.168.1.1"
        # onrobot_gripper_id = 0
        # self.onrobot_gripper = TwoFG7(ip, onrobot_gripper_id)
        # self.onrobot_gripper.twofg_grip_external(target_width=35, target_force=30, speed=100)        
        # time.sleep(2)
        # self.onrobot_gripper.twofg_grip_external(target_width=70, target_force=30, speed=100)
        
        
            

        self.fsm_state = "IDLE"
        
        self.dT = 1e-3
        self.speed_scale = 1.0
        self.timer = self.create_timer(self.dT, self.timer_callback)
        self.rck = Ruckig_controller(self.robot_utils)
        
        self.joint_limits = {
            "shoulder_rotation": (-3 * math.pi / 2, 3 * math.pi / 2),
            "shoulder_flexion": (-math.pi / 2 - 0.3, math.pi / 2 + 0.3),
            "elbow_flexion": (-0.05, math.pi),
            "forearm_rotation": (-3 * math.pi / 2, 3 * math.pi / 2),
            "wrist_flexion": (-math.pi / 2, math.pi / 2),
            "wrist_rotation": (-3 * math.pi / 2, 3 * math.pi / 2)
        }

        self.get_logger().info("Throwing Controller Init Done")

    def timer_callback(self):
        if self.joint_state_received:
            self.run_fsm.run(self)

    def publish_infos(self, data):
        infos = Float32MultiArray()
        infos.data.extend(data)
        self.infos_pub.publish(infos)
        
    def joy_callback(self, msg):
        if msg.buttons[0] == 1:
            self.gripper_state_open = False
            
        if msg.buttons[13] == 1:
            self.move_base = True
            self.get_logger().info(f"Platform set to move")
        if msg.buttons[14] == 1:
            self.move_base = False
            self.get_logger().info(f"Platform set static")


    ## ---- ROS conversion and callbacks functions ---- ##
    def convert_state_to_ROS(self, state):
        message = StampedJointState()
        message.joint_state.name = state.get_names()
        message.joint_state.position = state.get_positions().tolist()
        message.joint_state.velocity = state.get_velocities().tolist()
        message.joint_state.effort = state.get_torques().tolist()

        message.header.stamp = self.get_clock().now().to_msg()

        return message

    # def convert_reference_to_ROS(self, state):
    #     message = StampedJointState()
    #     message.joint_state.name = state.get_names()
    #     message.joint_state.position = self.f_position_trajectory(self.get_clock().now().nanoseconds * 1e-9).tolist()
    #     message.joint_state.velocity = self.f_velocity_trajectory(self.get_clock().now().nanoseconds * 1e-9).tolist()
    #     message.joint_state.effort = self.f_acceleration_trajectory(self.get_clock().now().nanoseconds * 1e-9).tolist()
    #     message.header.stamp = self.get_clock().now().to_msg()
        
    #     return message

    def convert_gain_to_ROS(self, stiffness, damping):
        # publish gains
        gain_msg = StampedJointState()
        gain_msg.joint_state.position = stiffness.tolist()
        gain_msg.joint_state.velocity = damping.tolist()
        gain_msg.header.stamp = self.get_clock().now().to_msg()

        return gain_msg
    
    def joint_state_callback(self, msg):
        self.robot_state.joint_state.update_state(msg)
        if not self.joint_state_received:
            self.joint_state_received = True
            self.get_logger().info("Received first joint state. Starting FSM.")
    
    def optimiser_callback(self, target_state):
        self.optimiser_pos = np.array(target_state.position)
        self.optimiser_vel = np.array(target_state.velocity)
        self.optimiser_acc = np.array(target_state.effort)

    # def box_callback(self, box_state):
    #     self.get_logger().info("box callback")
    #     # publish exp command to optimiser
    #     exp_command_msg = PointStamped()
    #     exp_command_msg.header.stamp = self.get_clock().now().to_msg()        
    #     exp_command_msg.point = Point(x=self.experiment_param[0], y=self.experiment_param[1], z=self.experiment_param[2])
    #     self.exp_command_pub.publish(exp_command_msg)

    def object_callback(self, object):
        proj = np.array([self.obj_com, 0, 0])
        quat = np.array([object.pose.orientation.x, object.pose.orientation.y, object.pose.orientation.z, object.pose.orientation.w])
        proj_vect = R.from_quat(quat).as_matrix() @ proj

        tmp_obj = copy.deepcopy(object)
        tmp_obj.pose.position.x += proj_vect[0]
        tmp_obj.pose.position.y += proj_vect[1]
        tmp_obj.pose.position.z += proj_vect[2]
        
        if self.free_flight:
            self.flight_traj.append(tmp_obj)
        return 0
    
    def target_callback(self, object):
        global desired_pose_rad
        # TODO verify necessity of deepcopy
        desired_pose_rad = np.array([copy.deepcopy(object.pose.position.x), 2*np.pi])
        desired_pose_rad = np.array([1.30, 2*np.pi])
        return 0

    def reset_callback(self, request, response):
        self.fsm_state = "IDLE_THROWING"
        response.success = True
        response.message = "OK"
        return response

    def set_throwing_target(self, request, response):
        self.get_logger().info("Inside set_throwing_target")
        if self.fsm_state == "IDLE_THROWING":
            self.throw_target.set_positions(np.array(request.target_state.position))
            self.throw_target.set_velocities(np.array(request.target_state.velocity))
            self.throw_target.set_torques(np.array(request.target_state.effort))
            response.status = "OK"
        else:
            self.get_logger().info(f"Cannot set target — current state is {self.fsm_state}")
            response.status = "OK"
        return response
        
    def send_traj_msg(self, pos, vel, acc, t):
        trajectory_msg = JointTrajectory()
        trajectory_msg.joint_names = list(self.joint_limits.keys())
        trajectory_msg.header = Header()
        trajectory_msg.header.stamp = self.get_clock().now().to_msg()
        
        point = JointTrajectoryPoint()
        point.positions = pos
        point.velocities = vel
        point.accelerations = acc
        point.time_from_start = Duration(seconds=t).to_msg()
        trajectory_msg.points.append(point)
        
        self.pub_traj.publish(trajectory_msg) 

    def send_full_traj_msg(self, joint_traj_ruckig, slow_speed=True):
        if slow_speed:
            speed_scale = 0.3
        else:
            speed_scale = 1.0

        trajectory_msg = JointTrajectory()
        trajectory_msg.joint_names = list(self.joint_limits.keys())
        trajectory_msg.header = Header()
        trajectory_msg.header.stamp = (self.get_clock().now() + Duration(seconds=0.5)).to_msg()
        t = 0.0
        while t <= joint_traj_ruckig.duration:
            pos, vel, acc = joint_traj_ruckig.at_time(t)
            point = JointTrajectoryPoint()
            point.positions = pos
            point.velocities = (np.array(vel) * speed_scale).tolist()
            point.accelerations = (np.array(vel) * speed_scale**2).tolist()
            point.time_from_start = Duration(seconds=t / speed_scale).to_msg()
            trajectory_msg.points.append(point)
            t += self.dT

        # Final point at end
        pos, vel, acc = joint_traj_ruckig.at_time(joint_traj_ruckig.duration)
        final_point = JointTrajectoryPoint()
        final_point.positions = pos
        final_point.velocities = vel
        final_point.accelerations = acc
        final_point.time_from_start = Duration(seconds=self.rck.joint_traj_ruckig.duration / speed_scale).to_msg()
        trajectory_msg.points.append(final_point)

        self.pub_traj.publish(trajectory_msg)
        
        new_duration = joint_traj_ruckig.duration/speed_scale
        return new_duration
        
    def send_full_traj_msg_linear(self):

        trajectory_msg = JointTrajectory()
        trajectory_msg.joint_names = list(self.joint_limits.keys())
        trajectory_msg.header = Header()
        trajectory_msg.header.stamp = (self.get_clock().now() + Duration(seconds=0.3)).to_msg()

        t = 0.0
        while t <= self.rck.time_traj_linear:
            pos, vel, acc = self.rck.linear_position_at_time(t)
            point = JointTrajectoryPoint()
            point.positions = list(pos)
            point.velocities = vel
            point.accelerations = acc
            point.time_from_start = Duration(seconds=t).to_msg()
            trajectory_msg.points.append(point)
            t += self.dT

        # Final point at end
        pos, vel, acc = self.rck.linear_position_at_time(self.rck.time_traj_linear)
        final_point = JointTrajectoryPoint()
        final_point.positions = list(pos)
        final_point.velocities = vel
        final_point.accelerations = acc
        final_point.time_from_start = Duration(seconds=self.rck.time_traj_linear).to_msg()
        trajectory_msg.points.append(final_point)

        self.pub_traj.publish(trajectory_msg)
        
    def get_full_trajectory(self, joint_names, stamp):

        trajectory_msg = JointTrajectory()
        trajectory_msg.joint_names = joint_names
        trajectory_msg.header = Header()
        trajectory_msg.header.stamp = stamp

        t = 0.0
        while t <= self.joint_traj_ruckig.duration:
            pos, vel, acc = self.joint_traj_ruckig.at_time(t)
            point = JointTrajectoryPoint()
            point.positions = pos
            point.velocities = vel
            point.accelerations = acc
            point.time_from_start = Duration(seconds=t).to_msg()
            trajectory_msg.points.append(point)
            t += self.dt

        # Final point at end
        pos, vel, acc = self.joint_traj_ruckig.at_time(self.joint_traj_ruckig.duration)
        final_point = JointTrajectoryPoint()
        final_point.positions = pos
        final_point.velocities = vel
        final_point.accelerations = acc
        final_point.time_from_start = Duration(seconds=self.rck.joint_traj_ruckig.duration).to_msg()
        trajectory_msg.points.append(final_point)

        return trajectory_msg
    
    def switch_controller(self, stop_controllers, start_controllers):
        """ Switches between controllers """
        req = SwitchController.Request()
        req.deactivate_controllers = stop_controllers
        req.activate_controllers = start_controllers
        req.strictness = SwitchController.Request.STRICT
        req.activate_asap = False

        future = self.switch_client.call_async(req)
        rclpy.spin_until_future_complete(self, future)

        if future.result():
            self.get_logger().info("Controller switch successful.")
        else:
            self.get_logger().error("Controller switch failed.")

    def deactivate_controller(self, stop_controllers):
        """ Switches between controllers """
        req = SwitchController.Request()
        req.deactivate_controllers = stop_controllers
        req.strictness = SwitchController.Request.STRICT
        req.activate_asap = False

        future = self.switch_client.call_async(req)
        rclpy.spin_until_future_complete(self, future)

        if future.result():
            self.get_logger().info("Controller deactivation successful.")
        else:
            self.get_logger().error("Controller deactivation failed.")

    def activate_controller(self, start_controllers):
        """ Switches between controllers """
        req = SwitchController.Request()
        req.activate_controllers = start_controllers
        req.strictness = SwitchController.Request.STRICT
        req.activate_asap = False

        future = self.switch_client.call_async(req)
        rclpy.spin_until_future_complete(self, future)

        if future.result():
            self.get_logger().info("Controller activation successful.")
        else:
            self.get_logger().error("Controller activation failed.")