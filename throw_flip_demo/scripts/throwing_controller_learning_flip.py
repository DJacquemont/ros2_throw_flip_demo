# run_fsm_ros2.py
import time
import numpy as np
import copy
# rclpy calls happen via the Node passed in as `self` of ThrowingController
import rclpy
import pandas as pd
import os
from pynput import keyboard
import matplotlib.pyplot as plt
from scipy.spatial.transform import Rotation as R
import subprocess
from datetime import datetime
import threading
import yaml
from utils import is_objective_reached
from class_throwing_controller import ThrowingController
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

# import state_representation as sr
from geometry_msgs.msg import PointStamped, Point
from std_msgs.msg import String

SIM = True
GRIPPER = False

global gripper_state


class run_fsm:
    def run(self):
        """
        Ported to ROS2 / rclpy. This method expects to be called as:
            self.run_fsm.run(self)
        where `self` is an instance of your ThrowingController Node (the Node migrated earlier).
        """
        

        # wait until joint states available
        # while True:
        #     robot_state = self.robot_state
        #     if robot_state.joint_state.get_positions() is not None:
        #         pose = robot_state.joint_state.get_positions()
        #         self.get_logger().info(f"Initial pose: {pose}")
        #         try:
        #             fk = self.robot_utils.forward_kinematic(pose)
        #             self.get_logger().info(f"Initial pose FK: {fk}")
        #         except Exception:
        #             self.get_logger().info("forward_kinematic failed (check robot_utils).")
        #         break

        # small pause as in original
        # time.sleep(2.0)

        # hz = 1.0 / self.dT
        # rate = rclpy.rate.Rate(hz)
        # rate = self.create_rate(hz)

        # ------------ CONTROL LOOP ------------ #
        self.gripper_info = []
        gripper_i = 0

        # Main loop — use rclpy.ok() like rospy.is_shutdown()
        # while rclpy.ok():
        # current_time as ROS2 clock seconds
        current_time_ros = self.get_clock().now()
        current_time = current_time_ros.nanoseconds * 1e-9

        # if GRIPPER:
        #     try:
        #         self.gripper_info.append([
        #             gripper_i,
        #             current_time,
        #             self.gripper_control.get_current(),
        #             self.gripper_control.get_pos(),
        #             self.gripper_control.object_detected(),
        #             self.fsm_state
        #         ])
        #     except Exception:
        #         # keep loop robust if gripper API changes or not connected
        #         self.gripper_info.append([gripper_i, current_time, None, None, None, self.fsm_state])
        #     gripper_i += 1

        # Poll data from franka-lightweight-interface via ZMQ

        ## --------------- ROBOT STATE --------------- ##
        robot_state = self.robot_state
        # if not robot_state:
        #     rate.sleep()
        #     continue

        current_position = robot_state.joint_state.get_positions()
        current_velocity = robot_state.joint_state.get_velocities()

        # Publish state and fsm for debug
        self.robot_state_pub.publish(self.convert_state_to_ROS(robot_state.joint_state))
        
        msg = String()
        msg.data = self.fsm_state
        self.fsm_state_pub.publish(msg)

        ## ---------------- FSM ---------------- ##

        ## Setup or reset variables prior to throwing ##
        if self.fsm_state == "IDLE":
            # plan to grasp pose

            # generate trajectory to grasp pose (use current position/velocity)
            # q_grasping = np.array([1.57, -3.03,  1.63, 0, 1.39,  np.pi])
            # q_grasping = np.array([1.57, -1.54, 1.63, 0, 1.39, np.pi])
            # self.rck.generate_trajectory(current_position, current_velocity, q_grasping, self.q0_dot)
            self.rck.generate_trajectory(current_position, current_velocity, self.q_grasping, self.q0_dot)
            # self.rck.generate_trajectory(current_position, current_velocity, self.q0, self.q0_dot) 

            # send full trajectory message to controller/publisher
            self.send_full_traj_msg(self.rck.joint_traj_ruckig)
            self.time_init = time.time()

            self.fsm_state = "GRASP_POSE"

        ## Go precisely above grasp position ##
        elif self.fsm_state == "GRASP_POSE":
            # wait until planned trajectory duration elapsed
            if time.time() - self.time_init >= self.rck.joint_traj_ruckig.duration + 4:
                self.fsm_state = "PICKING"
                self.get_logger().info("Picking object")
                if GRIPPER:
                    gripper_state = "wait"
                self.get_logger().info("Press C to close")

        elif self.fsm_state == "PICKING":
            if GRIPPER:
                if gripper_state == "close":
                    # Grip object
                    # self.gripper_control.close(block=False, force=30)
                    self.fsm_state = "GRIPPING"
                    self.time_closing = time.time()
            else:
                self.fsm_state = "GRIPPING"
                self.time_closing = time.time()

        ## Do nothing until gripper has gripped something ##
        elif self.fsm_state == "GRIPPING":
            if time.time() - self.time_closing > 1.0:
                self.fsm_state = "ABOVE_GRASP_POVE"
                self.get_logger().info("Linear Traj -> Going Up")
                # generate linear trajectory and publish
                self.rck.generate_linear_trajectory(current_position, distance=0.2)
                self.send_full_traj_msg_linear()

        ## Go precisely above ball position ##
        elif self.fsm_state == "ABOVE_GRASP_POVE":
            if self.rck.is_linear_trajectory_finished():
                self.rck.generate_trajectory(current_position, current_velocity, self.q0, self.q0_dot)
                self.send_full_traj_msg(self.rck.joint_traj_ruckig)
                self.fsm_state = "HOMING"

        ## Go precisely above ball position (home) ##
        elif self.fsm_state == "HOMING":
            if self.rck.is_trajectory_finished():
                self.fsm_state = "IDLE_THROWING"
                self.command_published = False

        ## Prepare for throwing by publishing the command to the optimiser ##
        elif self.fsm_state == "IDLE_THROWING":
            if self.command_published == False:
                exp_command_msg = PointStamped()
                exp_command_msg.header.stamp = self.get_clock().now().to_msg()
                exp_command_msg.point = Point(x=self.experiment_param[0],
                                                y=self.experiment_param[1],
                                                z=self.experiment_param[2])
                self.exp_command_pub.publish(exp_command_msg)
                self.get_logger().info("Published experiment_param")
                self.command_published = True

            if self.throw_target.get_positions() is not None:
                self.get_logger().info("Generating throw trajectory")
                q_throw = self.throw_target.get_positions()
                q_throw_dot = self.throw_target.get_velocities()
                # clear throw target to avoid reusing it
                self.throw_target.set_positions(None)
                self.throw_target.set_velocities(None)

                # generate trajectory to throwing target
                self.rck.generate_trajectory(current_position,
                                                current_velocity,
                                                q_throw,
                                                q_throw_dot)
                traj_to_throw = self.rck.get_full_trajectory(list(self.joint_limits.keys()), self.get_clock().now().to_msg())
                duration_throw = self.rck.joint_traj_ruckig.duration

                # Stitching trajectories (throw + slow)
                delta_t_slow = 0.01  # [s]
                t = np.arange(0, delta_t_slow + self.dT, self.dT)
                # slowing acceleration profile
                q_slow_dotdot = - self.experiment_param[2] * q_throw_dot

                # column vector for broadcasting
                t_col = t[:, np.newaxis]
                q_slow_dot = q_throw_dot + q_slow_dotdot * t_col
                q_slow = q_throw + q_throw_dot * t_col + 0.5 * q_slow_dotdot * (t_col ** 2)

                traj_slow = JointTrajectory()
                traj_slow.joint_names = traj_to_throw.joint_names

                traj_slow.points = []
                for i in range(len(t)):
                    p = JointTrajectoryPoint()
                    p.positions = q_slow[i].tolist()
                    p.velocities = q_slow_dot[i].tolist()
                    # acceleration must be length-N array
                    p.accelerations = q_slow_dotdot.tolist()
                    # time_from_start: duration from start of publish to that point
                    p.time_from_start = rclpy.duration.Duration(seconds=(duration_throw + float(t[i]) + self.dT)).to_msg()
                    traj_slow.points.append(p)

                # concatenate
                full_traj = JointTrajectory()
                full_traj.joint_names = traj_to_throw.joint_names
                full_traj.points = traj_to_throw.points + traj_slow.points
                full_traj.header.stamp = self.get_clock().now().to_msg()

                self.get_logger().info("Publishing concatenated THROW+SLOW trajectory")
                self.get_logger().info(f"Total points: {len(full_traj.points)}")

                self.pub_traj.publish(full_traj)
                self.time_init = time.time()
                self.motion_duration = duration_throw + delta_t_slow

                self.fsm_state = "THROWING"

        ## Follows throwing trajectory with impedance control ##
        elif self.fsm_state == "THROWING":
            # Use wallclock time to schedule gripper open/release event
            gripper_delay_old = 50e-3
            # if (rospy.get_time() - (self.rck.joint_traj_ruckig.duration + self.rck.time_init_traj)) > -gripper_delay_old:
            if (time.time() - (self.time_init + self.motion_duration)) > -gripper_delay_old:
                # schedule release time using ROS clock
                time_start_release = self.get_clock().now().nanoseconds * 1e-9
                self.time_open_gripper = time_start_release
                # if GRIPPER:
                #     # open gripper non-blocking (API adapted)
                #     self.gripper_control.open(vel=0.1, block=False)
                self.free_flight = True
                self.fsm_state = "SLOWING"

        ## Slow down to reach throwing position with zero velocity ##
        elif self.fsm_state == "SLOWING":
            if np.linalg.norm(current_velocity) < 0.1:
                self.get_logger().info("slowing finished")
                self.fsm_state = "COMPLETE"

            # sleep to maintain rate
            # self.get_logger().info("About to sleep")
            # rate.sleep()

# ------------------------------------------------------------------------------------
# Data saving helpers (unchanged)
# ------------------------------------------------------------------------------------
def save_progress(filename, data):
    df = pd.DataFrame(data, columns=['pitch', 'speed', 'damping', 'throw', 'x', 'y', 'z', 'qx', 'qy', 'qz', 'qw', 'time_enter_flying'])
    df.to_csv(filename, index=False)

def save_trajectory(filename, data):
    df = pd.DataFrame(data, columns=['seq', 'secs', 'x', 'y', 'z', 'qx', 'qy', 'qz', 'qw', 'time_enter_flying'])
    df.to_csv(filename, index=False)

def save_gripper(filename, data):
    df = pd.DataFrame(data, columns=['seq', 'secs', 'current', 'pos', 'object', 'fsm_state'])
    df.to_csv(filename, index=False)

def load_progress(folder_name, file_name):
    os.makedirs(folder_name, exist_ok=True)
    if os.path.exists(os.path.join(folder_name, file_name)):
        return pd.read_csv(os.path.join(folder_name, file_name))
    else:
        return pd.DataFrame(columns=[
            'ID', 'Trial', 'date',
            'object_mass', 'COM_state', 'COM_offset', 'Desired_grasp_angle', 'Inertia', 'Friction',
            'Pitch', 'Speed', 'Damping', 'Throw',
            'Landing_pos', 'Landing_angle', 'time_enter_flying'])

# ------------------------------------------------------------------------------------
# Keyboard + plotting helpers (unchanged)
# ------------------------------------------------------------------------------------
def on_press(key):
    global save_state, gripper_state
    try:
        if key.char == 's':
            save_state = "save"
        elif key.char == 'd':
            save_state = "delete"
        elif key.char == 'c':
            gripper_state = "close"
            print("Gripper closing")
    except AttributeError:
        pass

def start_keyboard_listener():
    listener = keyboard.Listener(on_press=on_press)
    listener.start()

def plot_xz_coordinates(pose_array):
    x_coords = [pose.pose.position.x for pose in pose_array]
    z_coords = [pose.pose.position.z for pose in pose_array]
    plt.figure()
    plt.plot(x_coords, z_coords, marker='o', linestyle='-', color='b', label='x-z trajectory')
    plt.xlabel('X coordinate'); plt.ylabel('Z coordinate')
    plt.title('X-Z Coordinates of PoseStamped Array')
    plt.legend(); plt.grid(True); plt.show()

def param_to_string(experiment_param):
    pitch, speed, damping = experiment_param
    return f"pitch_{pitch}_speed_{speed}_damping_{damping}".replace('.', '_')

def write_experiment_yaml(exp_name, obj_lenght, obj_mass, obj_com, com_state, desired_grasp_angle,
                          friction, pitches, speeds, dampings, trial_reps, filename='config.yaml'):
    current_date = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    yaml_content = {
        'experiment_name': exp_name,
        'date': current_date,
        'parameters': {
            'obj_lenght': obj_lenght,
            'object_mass': obj_mass,
            'obj_com': obj_com,
            'com_state': com_state,
            'Desired_grasp_angle': desired_grasp_angle,
            'contact_patch': friction,
            'throwing_pitch': pitches,
            'nominal_speed': speeds,
            'dampings': dampings
        },
        'trial_settings': {'repetitions_per_combo': trial_reps}
    }
    with open(filename, 'w') as yaml_file:
        yaml.dump(yaml_content, yaml_file, default_flow_style=False)

# ------------------------------------------------------------------------------------
# Main experiment
# ------------------------------------------------------------------------------------
if __name__ == '__main__':

    listener_thread = threading.Thread(target=start_keyboard_listener, daemon=True)
    listener_thread.start()

    save_state = "wait"
    gripper_state = "wait"
    flight_traj = []
    obj_lenght = 0.24  # [m]
    table_z = -0.18    # [m]
    com_state = '1'
    obj_com = 0.12
    object_mass = 0.1
    obj_inertia = (0.0, 0.0, 0.0)
    friction = 'normal'
    desired_grasp_angle = 0.0

    rclpy.init()
    throwing_controller = ThrowingController(obj_com=obj_com, run_fsm=run_fsm)

    throws_per_param = 15
    pitch_values = [[0.2, 0.8], [0.5]]
    speed_values = [[0.85, 1.15], [1.0]]
    damping_values = [[0.2, 1.4], [0.8]]

    mesh_experiment_param = []
    for i in range(len(pitch_values)):
        p, s, d = np.meshgrid(pitch_values[i], speed_values[i], damping_values[i], indexing='ij')
        mesh_experiment_param.append(np.vstack([p.ravel(), s.ravel(), d.ravel()]).T)
    mesh_experiment_param = np.vstack(mesh_experiment_param)

    test_number = 5
    if test_number == 5:
        mesh_experiment_param = np.array([[0.849999975132002, 1.17280824103403, 0.436178818096356]])

    name_file = "experiment_progress"
    name_folder = "Robot_Throwing_Experiments"
    log_folder = f"log_{datetime.now().strftime('%y%m%d')}_{obj_com}_com_{mesh_experiment_param.shape[0]*throws_per_param}_throws"
    rosbag_filename = "log.bag"

    num_exp = mesh_experiment_param.shape[0]

    dir_path = os.path.dirname(os.path.realpath(__file__))
    progress_folder = os.path.join(dir_path, "..", "analysis", log_folder, name_folder)
    df_metadata = load_progress(progress_folder, file_name='metadata.csv')
    i = j = 0

    write_experiment_yaml(name_folder, obj_lenght, object_mass, obj_com, com_state,
                          desired_grasp_angle, friction, pitch_values, speed_values,
                          damping_values, throws_per_param,
                          filename=os.path.join(progress_folder, 'config.yaml'))

    
    while i < num_exp:
        experiment_param = tuple(mesh_experiment_param[i])
        experiment_name = f"COM_{com_state}_pitch_{experiment_param[0]}_speed_{experiment_param[1]}_damping_{experiment_param[2]}".replace('.', '')
        experiment_folder = os.path.join(progress_folder, experiment_name)
        df_summary_exp = load_progress(experiment_folder, file_name='summary.csv')

        if j < throws_per_param:
            trial_name = f"{experiment_name}_T{j+1}"
            trial_folder = os.path.join(experiment_folder, f"T{j+1}")

            if trial_name in df_metadata["ID"].values:
                j += 1
                continue
            else:
                os.makedirs(trial_folder, exist_ok=True)
            
            

            # --- ROS2 bag record (instead of rosbag) ---
            rosbag_process = subprocess.Popen(
                ["ros2", "bag", "record", "-o", os.path.join(trial_folder, rosbag_filename),
                 "/vrpn_client_node/com_bar/pose",
                 "/vrpn_client_node/com_bar/pose_com",
                 "/vrpn_client_node/com_bar/pose_from_franka_base16",
                 "/vrpn_client_node/franka_base16/pose",
                 "/vrpn_client_node/darko_target_box/pose",
                 "/vrpn_client_node/darko_target_box/pose_from_franka_base16",
                 "/target_state",
                 "/robot_state",
                 "/real_trajectory",
                 "/joint_trajectory",
                 "/infos",
                 "/fsm_state",
                 "/exp_command",
                 "/controller_command",
                 "/controller_torque",
                 "/controller_gain",
                 "/box_position",
                 "/Robotiq2FGripperRobotOutput",
                 "/Robotiq2FGripperRobotInput"
                 ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL
            )

            print(f"Experiment param number: {i+1}/{num_exp}")
            print(f"N throw for experiment: {j+1}/{throws_per_param}")
            print("Current experiment param:", experiment_param)

            throwing_controller.experiment_param = experiment_param
            throwing_controller.fsm_state = "IDLE"


            try:
                throwing_controller.deactivate_controller(['freedrive_controller'])
                throwing_controller.activate_controller(['joint_trajectory_controller'])
                throwing_controller.deactivate_controller(['freeze_controller'])
                while throwing_controller.fsm_state != "COMPLETE":
                    rclpy.spin_once(throwing_controller)

            except KeyboardInterrupt:
                throwing_controller.activate_controller(['freeze_controller'])
                throwing_controller.deactivate_controller(['joint_trajectory_controller'])
                pass

            finally:
                throwing_controller.activate_controller(['freeze_controller'])
                throwing_controller.deactivate_controller(['joint_trajectory_controller'])
                throwing_controller.get_logger().info("Stopping robot + platform and shutting down...")
            
            print("Object thrown")

            while True:
                if throwing_controller.flight_traj:
                    objective_reached, _ = is_objective_reached(
                        throwing_controller.flight_traj[-1].pose, table_z, obj_lenght, obj_com)
                else:
                    objective_reached = True
                if throwing_controller.flight_traj and objective_reached:
                    pose = throwing_controller.flight_traj[-1].pose
                    position = pose.position
                    orientation = pose.orientation
                    x, y, z = position.x, position.y, position.z
                    qx, qy, qz, qw = orientation.x, orientation.y, orientation.z, orientation.w
                    break

            print("Object landed")

            rosbag_process.terminate()
            rosbag_process.wait()

            time_enter_flying = throwing_controller.time_open_gripper + 0.2
            throwing_controller.free_flight = False

            print("Press S to save and D to delete data of current throw")
            save_state = "wait"

            while True:
                if save_state == "save":
                    df_summary_exp.loc[len(df_summary_exp)] = {
                        'ID': trial_name, 'Trial': f"T{j+1}", 'object_mass': object_mass,
                        'COM_state': com_state, 'COM_offset': obj_com,
                        'Desired_grasp_angle': desired_grasp_angle, 'Inertia': obj_inertia,
                        'Friction': friction, 'Pitch': experiment_param[0],
                        'Speed': experiment_param[1], 'Damping': experiment_param[2], 'Throw': j,
                        'Landing_pos': (x, y, z), 'Landing_angle': (qw, qx, qy, qz),
                        'time_enter_flying': time_enter_flying,
                        'date': datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
                    df_summary_exp.to_csv(os.path.join(experiment_folder, 'summary.csv'), index=False)

                    df_metadata.loc[len(df_metadata)] = df_summary_exp.iloc[-1]
                    df_metadata.to_csv(os.path.join(progress_folder, 'metadata.csv'), index=False)

                    # save trajectory
                    progress_file_traj = os.path.join(trial_folder, f"{param_to_string(experiment_param)}_N_{j+1}.csv")
                    rows = []
                    for pose in throwing_controller.flight_traj:
                        t = Time.from_msg(pose.header.stamp).nanoseconds * 1e-9
                        new_row = [pose.header.seq, t,
                                   pose.pose.position.x, pose.pose.position.y, pose.pose.position.z,
                                   pose.pose.orientation.x, pose.pose.orientation.y,
                                   pose.pose.orientation.z, pose.pose.orientation.w, time_enter_flying]
                        rows.append(new_row)
                    save_trajectory(progress_file_traj, rows)
                    # save_gripper(os.path.join(trial_folder, "gripper_info.csv"), throwing_controller.gripper_info)
                    print("Data saved")
                    j += 1
                    break

                elif save_state == "delete":
                    if os.path.exists(os.path.join(trial_folder, rosbag_filename)):
                        os.remove(os.path.join(trial_folder, rosbag_filename))
                    print("Data NOT saved")
                    break

            throwing_controller.flight_traj = []

            # ROS 2 shutdown condition
            if not rclpy.ok():
                rosbag_process.terminate()
                rosbag_process.wait()
                print("Rosbag stopped and saved")
                write_experiment_yaml(name_folder, obj_lenght, object_mass, obj_com, com_state,
                                      desired_grasp_angle, friction, pitch_values, speed_values,
                                      damping_values, throws_per_param,
                                      filename=os.path.join(progress_folder, 'config.yaml'))
                break
        else:
            i += 1
            j = 0

    write_experiment_yaml(name_folder, obj_lenght, object_mass, obj_com, com_state,
                          desired_grasp_angle, friction, pitch_values, speed_values,
                          damping_values, throws_per_param,
                          filename=os.path.join(progress_folder, 'config.yaml'))

    rclpy.shutdown()
