import time
import copy
import rclpy
from rclpy.node import Node
import numpy as np
import scipy.interpolate
import math

from scipy.spatial.transform import Rotation as R
# from robot_utils.robot_utils import RobotUtils # type: ignore
from throw_flip_demo.robot_utils import RobotUtils
# from robot_interface.robot_interface import RobotInterface # type: ignore
# import robotiq_2f_gripper_control.robotiq2FGripperControl # type: ignore
# import state_representation as sr
# from controllers import create_joint_controller, CONTROLLER_TYPE

# from network_interfaces.control_type import ControlType
# from network_interfaces.zmq.network import CommandMessage

from throw_flip_demo_interfaces.msg import StampedJointState
from throw_flip_demo_interfaces.msg import Trajectory
from throw_flip_demo_interfaces.srv import SetTarget
from std_srvs.srv import Trigger
from std_msgs.msg import String, Float32MultiArray, Float64MultiArray, Header
from geometry_msgs.msg import PointStamped, Point, PoseStamped
from sensor_msgs.msg import JointState
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
from controller_manager_msgs.srv import SwitchController
from rclpy.duration import Duration

# from class_ruckig_controller import Ruckig_controller
from throw_flip_demo.ruckig_controller import Ruckig_controller

NB_JOINTS = 6
GRIPPER = False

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
        self.pub_traj = self.create_publisher(JointTrajectory, '/joint_trajectory_controller/joint_trajectory', 10)
        
        # Create subscribers
        self.create_subscription(JointState, "joint_states", self.joint_state_callback, 1)
        self.create_subscription(PointStamped, 'box_position', self.box_callback, 1)
        self.create_subscription(JointState, "target_state", self.optimiser_callback, 1)
        self.create_subscription(PoseStamped, "vrpn_client_node/com_bar/pose_from_franka_base16", self.object_callback, 1)
        self.create_subscription(PoseStamped, "vrpn_client_node/target_cup_big/pose_from_franka_base16", self.target_callback, 1)
        
        # Create services
        self.create_service(Trigger, 'reset_app', self.reset_callback)
        self.create_service(SetTarget, "set_target", self.set_throwing_target)
        self.switch_client = self.create_client(SwitchController, '/controller_manager/switch_controller')
        while not self.switch_client.wait_for_service(timeout_sec=1.0):
            self.get_logger().info("Waiting for switch_controller service...")

        # Utility class for robot kinematic
        # self.robot_utils = RobotUtils()
        self.robot_utils = RobotUtils(margin_position=0.5, margin_velocity=0.5, margin_acceleration=0.5 )
        self.rck = Ruckig_controller(self.robot_utils)
        # self.robot_utils.margin_position = 0.95
        # self.robot_utils.margin_velocity = 0.9
        # self.robot_utils.margin_acceleration = 0.2
        # self.robot_utils.q_center = 0.5*(self.robot_utils.max_position+self.robot_utils.min_position)
        self.robot_utils.q_center = np.array([0.0, -1.54, 2.03, 0, 1.16, -np.pi])
        #min = np.array([-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973])
        #max = np.array([ 2.8973,  1.7628,  2.8973, -0.0698,  2.8973,  3.7525,  2.8973])

        
        self.q0 = self.robot_utils.q_center
        self.q0_dot = np.zeros(6)
        # rotation = R.from_euler('xyz', [-183, 0, 180/2], degrees=True).as_matrix() #XYZ rotation angles
        # translation = np.array([0.39, 0.405, 0.252])
        # self.q_grasping = self.robot_utils.inverse_kinematics(rotation, translation, self.q0)
        self.q_grasping = np.array([-1.48, -0.23, 2.52, 0.0, -0.95, -np.pi])
        
        # TO ERASE IF NOT NEEDED
        self.time_init = None

        # Connect to franka interface
        # self.robot_interface = RobotInterface("*:1601", "*:1602")

        # Control variables from control libraries
        # self.target_state = sr.JointState("panda", NB_JOINTS) 
        # self.current_state = sr.JointState("panda", NB_JOINTS) 

        # Control variables
        # self.command = CommandMessage()
        # self.command.control_type = [ControlType.EFFORT.value]
        # self.controller = create_joint_controller(CONTROLLER_TYPE.IMPEDANCE, NB_JOINTS)

        self.stiffness = np.array([240, 240, 200, 170, 80, 50])*0.3/1.2
        self.stiffness_tubing = np.array([240, 240, 200, 170, 80, 50])*0.1/1.2

        self.damping = np.array([20, 15, 13, 10, 7, 4])*1.5/1.2
        self.damping_tubing = np.array([20, 15, 13, 10, 7, 4])*10.0/1.2
        self.damping_parameter = np.array([20, 15, 13, 10, 7, 4])

        # Commands from throwing optimiser
        self.optimiser_pos = np.zeros(NB_JOINTS)
        self.optimiser_vel = np.zeros(NB_JOINTS)
        self.optimiser_acc = np.zeros(NB_JOINTS)

        # Init reference trajectories
        self.f_position_trajectory = lambda t : np.zeros(NB_JOINTS)
        self.f_velocity_trajectory = lambda t : np.zeros(NB_JOINTS)
        self.f_acceleration_trajectory = lambda t : np.zeros(NB_JOINTS)

        # if GRIPPER:
        #     self.gripper_control = robotiq_2f_gripper_control.robotiq2FGripperControl.Robotiq2FGGripperControl()
        #     # Wait for gripper connection
        #     self.gripper_control.wait_for_connection()
        #     # if closed 
        #     if not self.gripper_control.is_opened():
        #         self.gripper_control.open(block=False) 
        #         self.gripper_control.wait_until_stopped()
        #     else:
        #             # if open
        #             self.gripper_control.close(block=False)
        #             self.gripper_control.wait_until_stopped()
        #             time.sleep(2.0)
        #             self.gripper_control.open(block=False) 
        #             self.gripper_control.wait_until_stopped()

        #     # print("gripper fault status: ", self.gripper_control.get_fault_status())
        #     print("gripper connected!")  

        self.time_throw = np.inf # Planned time of throwing

        self.fsm_state = "IDLE"
        # self.set_gains(self.stiffness, self.damping)
        
        self.dT = 1e-3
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

    # def run(self):
    #     self.run_fsm.run(self)

    def publish_infos(self, data):
        infos = Float32MultiArray()
        infos.data.extend(data)
        self.infos_pub.publish(infos)

    # Compute and send torque command from joint position and velocity error.
    # An additional torque can be given (used here to add integral error)
    # def send_torque_command(self, robot_state, additional_torque=np.zeros(NB_JOINTS), publish_total_torque=False):

    #     # Update current state
    #     self.current_state.set_positions(robot_state.joint_state.get_positions())
    #     self.current_state.set_velocities(robot_state.joint_state.get_velocities())

        
    #     # Compute command
    #     command_torques = self.controller.compute_command(self.target_state, self.current_state)
    #     # self.command.joint_state.set_velocities(np.ones(NB_JOINTS)) # Activate friction compensation

    #     error_position = self.target_state.get_positions() - self.current_state.get_positions()
    #     error_velocity = self.target_state.get_velocities() - self.current_state.get_velocities()
    #     error_acceleration = self.target_accleration
    #     self.publish_infos(np.concatenate((error_position, error_velocity, error_acceleration)))
        
    #     # total_torque = command_torques.get_torques() + robot_state.mass.get_value() @ self.target_accleration + additional_torque
    #     total_torque = command_torques.get_torques() + additional_torque # already activating gravity_compensation_controller
        
    #     # Send it via ZMQ
    #     # self.command.joint_state.set_torques(total_torque)
    #     # self.robot_interface.send_command(self.command)
    #     msg = Float64MultiArray()
    #     msg.data = total_torque
    #     self.commands_effort_controller.publish(msg)
    #     # message.joint_state.name = state.get_names()

    #     # publish command
    #     message = StampedJointState()
    #     message.joint_state.position = self.target_state.get_positions().tolist()
    #     message.joint_state.velocity = self.target_state.get_velocities().tolist()
    #     message.joint_state.effort = self.target_accleration
    #     message.header.stamp = self.get_clock().now().to_msg()
    #     self.controller_command_pub.publish(message)

    #     # publish torque command
    #     # publish command
    #     if publish_total_torque == True:
    #         message_total_torque = StampedJointState()
    #         message_total_torque.joint_state.effort = total_torque
    #         message_total_torque.header.stamp = message.header.stamp 
    #         self.controller_torque_pub.publish(message)
    #     return total_torque

    # def send_stable_torque(self, reset_target=True):

    #     robot_state = None
    #     while not robot_state:
    #         robot_state = self.robot_state
    #         time.sleep(self.dT)
            
    #     current_position = robot_state.joint_state.get_positions()
    #     current_velocity = robot_state.joint_state.get_velocities()
    #     if reset_target:
    #         self.rck.generate_trajectory(current_position, current_velocity, self.q0, self.q0_dot)
            
    #     self.set_gains(self.stiffness, self.damping)
        
    #     stable_position = False
    #     while not stable_position: 
    #         if reset_target:
    #             position, velocity, acceleration = self.rck.get_trajectory()
    #             self.set_target(position, velocity, acceleration)
            
            
    #         robot_state = self.robot_state
    #         if not robot_state:
    #             continue
    #         else:
    #             self.send_torque_command(robot_state)
    #             if self.rck.is_trajectory_finished():
    #                 stable_position = True

    #         time.sleep(self.dT)

    # def set_gains(self, stiffness, damping):
    #     self.controller_gain_pub.publish(self.convert_gain_to_ROS(stiffness, damping))
    #     self.controller.set_parameter_value("stiffness", stiffness.tolist(), sr.ParameterType.DOUBLE_ARRAY)
    #     self.controller.set_parameter_value("damping", damping.tolist(), sr.ParameterType.DOUBLE_ARRAY)
            
    # def set_target(self, position, velocity=np.zeros(NB_JOINTS), acceleration=np.zeros(NB_JOINTS)):
    #     self.target_state.set_positions(position)
    #     self.target_state.set_velocities(velocity)
    #     # For now acceleration is added as feedforward term
    #     # Does not work well with the impedance controller
    #     # self.target_state.set_accelerations(acceleration) doesn't give the same result
    #     self.target_accleration = acceleration    


    ## ---- ROS conversion and callbacks functions ---- ##
    def convert_state_to_ROS(self, state):
        message = StampedJointState()
        message.joint_state.name = state.get_names()
        message.joint_state.position = state.get_positions().tolist()
        message.joint_state.velocity = state.get_velocities().tolist()
        message.joint_state.effort = state.get_torques().tolist()

        message.header.stamp = self.get_clock().now().to_msg()

        return message

    def convert_reference_to_ROS(self, state):
        message = StampedJointState()
        message.joint_state.name = state.get_names()
        message.joint_state.position = self.f_position_trajectory(self.get_clock().now().nanoseconds * 1e-9).tolist()
        message.joint_state.velocity = self.f_velocity_trajectory(self.get_clock().now().nanoseconds * 1e-9).tolist()
        message.joint_state.effort = self.f_acceleration_trajectory(self.get_clock().now().nanoseconds * 1e-9).tolist()
        message.header.stamp = self.get_clock().now().to_msg()
        
        return message

    def convert_gain_to_ROS(self, stiffness, damping):
        # publish gains
        gain_msg = StampedJointState()
        gain_msg.joint_state.position = stiffness.tolist()
        gain_msg.joint_state.velocity = damping.tolist()
        gain_msg.header.stamp = self.get_clock().now().to_msg()
        # self.controller_gain_pub.publish(gain_msg)

        return gain_msg
    
    def joint_state_callback(self, msg):
        self.robot_state.joint_state.update_state(msg)
        if not self.joint_state_received:
            self.joint_state_received = True
            self.get_logger().info("Received first joint state. Starting FSM.")

        # if not self.joint_state_received:
        #     self.joint_state_received = True
        #     self.get_logger().info("Received first joint state. Starting FSM.")
        #     self.fsm_timer = self.create_timer(0.001, self.fsm_step)  # Now start FSM at 1000 Hz
    
    def optimiser_callback(self, target_state):
        self.optimiser_pos = np.array(target_state.position)
        self.optimiser_vel = np.array(target_state.velocity)
        self.optimiser_acc = np.array(target_state.effort)

    def box_callback(self, box_state):
        self.get_logger().info("box callback")
        # publish exp command to optimiser
        exp_command_msg = PointStamped()
        exp_command_msg.header.stamp = self.get_clock().now().to_msg()        
        exp_command_msg.point = Point(x=self.experiment_param[0], y=self.experiment_param[1], z=self.experiment_param[2])
        self.exp_command_pub.publish(exp_command_msg)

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
        # self.set_gains(self.stiffness, self.damping)
        # self.target_state.set_velocities(self.q0_dot)
        response.success = True
        response.message = "OK"
        return response

    def set_throwing_target(self, request, response):
        self.get_logger().info("Inside set_throwing_target")
        if self.fsm_state == "IDLE_THROWING":
            self.throw_target.set_positions(np.array(request.target_state.position))
            self.throw_target.set_velocities(np.array(request.target_state.velocity))
            # self.set_gains(self.stiffness, self.damping)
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
        # point.time_from_start = rclpy.duration.Duration(seconds=t).to_msg()
        point.time_from_start = Duration(seconds=t).to_msg()
        trajectory_msg.points.append(point)
        
        self.pub_traj.publish(trajectory_msg) 

    def send_full_traj_msg(self, joint_traj_ruckig):

        trajectory_msg = JointTrajectory()
        trajectory_msg.joint_names = list(self.joint_limits.keys())
        trajectory_msg.header = Header()
        # trajectory_msg.header.stamp = self.get_clock().now().to_msg() + rclpy.duration.Duration(seconds=0.5).to_msg()
        trajectory_msg.header.stamp = (self.get_clock().now() + Duration(seconds=0.5)).to_msg()
        # trajectory_msg.header.stamp = self.get_clock().now().to_msg()
        t = 0.0
        while t <= joint_traj_ruckig.duration:
            pos, vel, acc = joint_traj_ruckig.at_time(t)
            point = JointTrajectoryPoint()
            point.positions = pos
            # print("Point published: ", pos)
            point.velocities = vel
            point.accelerations = acc
            point.time_from_start = Duration(seconds=t).to_msg()
            trajectory_msg.points.append(point)
            t += self.dT

        # Final point at end
        pos, vel, acc = joint_traj_ruckig.at_time(joint_traj_ruckig.duration)
        final_point = JointTrajectoryPoint()
        final_point.positions = pos
        final_point.velocities = vel
        final_point.accelerations = acc
        # final_point.time_from_start = rclpy.duration.Duration(seconds=self.rck.joint_traj_ruckig.duration).to_msg()
        final_point.time_from_start = Duration(seconds=self.rck.joint_traj_ruckig.duration).to_msg()
        trajectory_msg.points.append(final_point)

        self.pub_traj.publish(trajectory_msg)
        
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
        req.activate_asap = True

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
        req.activate_asap = True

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
        req.activate_asap = True

        future = self.switch_client.call_async(req)
        rclpy.spin_until_future_complete(self, future)

        if future.result():
            self.get_logger().info("Controller activation successful.")
        else:
            self.get_logger().error("Controller activation failed.")