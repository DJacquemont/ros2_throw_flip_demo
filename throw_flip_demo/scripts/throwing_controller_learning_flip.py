# run_fsm_ros2.py
import time
import numpy as np
import copy
import shutil
# rclpy calls happen via the Node passed in as `self` of ThrowingController
import rclpy
from rclpy.time import Time
import pandas as pd
import os
from pynput import keyboard
import matplotlib.pyplot as plt
from scipy.spatial.transform import Rotation as R
import subprocess
from datetime import datetime
import threading
import yaml
from throw_flip_demo.utils import is_objective_reached
from throw_flip_demo.class_throwing_controller import ThrowingController, ACTIVATE_GRIPPER
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

# import state_representation as sr
from geometry_msgs.msg import PointStamped, Point
from std_msgs.msg import String

class run_fsm:
    def run(self):
        global gripper_state
        current_time_ros = self.get_clock().now()

        if ACTIVATE_GRIPPER:
            gripper_status = self.gripper_control.read_status()
            self.gripper_info.append([
                self.gripper_i,
                current_time_ros.nanoseconds * 1e-9,
                gripper_status.current,
                gripper_status.opening,
                gripper_status.obj_detected,
                self.fsm_state
            ])
            self.gripper_i += 1


        robot_state = self.robot_state
        current_position = robot_state.joint_state.get_positions()
        current_velocity = robot_state.joint_state.get_velocities()
        self.robot_state_pub.publish(self.convert_state_to_ROS(robot_state.joint_state))
        msg = String()
        msg.data = self.fsm_state
        self.fsm_state_pub.publish(msg)

        ## ---------------- FSM ---------------- ##
        
        if self.fsm_state == "IDLE":
            self.rck.generate_trajectory(current_position, current_velocity, self.q0, self.q0_dot)
            # self.rck.generate_trajectory(current_position, current_velocity, self.q_grasping, self.q0_dot)
            self.send_full_traj_msg(self.rck.joint_traj_ruckig)
            self.time_init = time.time()

            self.fsm_state = "TO_GRASP_POSE"

        if self.fsm_state == "TO_GRASP_POSE":
            if (time.time() - self.time_init >= self.rck.joint_traj_ruckig.duration * (1/self.speed_scale) + 1) and np.linalg.norm(current_velocity) < 0.1:
                # self.rck.generate_trajectory(current_position, current_velocity, self.q0, self.q0_dot)
                self.rck.generate_trajectory(current_position, current_velocity, self.q_grasping, self.q0_dot)
                self.send_full_traj_msg(self.rck.joint_traj_ruckig)
                self.time_init = time.time()

                self.fsm_state = "GRASP_POSE"

        elif self.fsm_state == "GRASP_POSE":
            if time.time() - self.time_init >= self.rck.joint_traj_ruckig.duration * (1/self.speed_scale) + 1:
                self.fsm_state = "PICKING"
                self.get_logger().info("Picking object")
                if ACTIVATE_GRIPPER:
                    gripper_state = "wait"
                self.get_logger().info("Press C to close")

        elif self.fsm_state == "PICKING":
            if gripper_state == "close":
                self.get_logger().info("Gripper closing")
                if ACTIVATE_GRIPPER:
                    self.gripper_control.go_to(opening=0, speed=150, force=30, blocking_call=False)
                self.fsm_state = "GRIPPING"
                self.time_closing = time.time()

        elif self.fsm_state == "GRIPPING":
            if time.time() - self.time_closing > 1.0:
                self.fsm_state = "ABOVE_GRASP_POVE"
                self.get_logger().info("Moving up")
                self.rck.generate_linear_trajectory(current_position, distance=0.2)
                self.send_full_traj_msg_linear()

        elif self.fsm_state == "ABOVE_GRASP_POVE":
            if self.rck.is_linear_trajectory_finished():
            #     self.command_published = False
            #     self.fsm_state = "IDLE_THROWING"
                qH =  np.array([0., -0.23, 1.661, 0.033, 1.639, 3.116])
                self.rck.generate_trajectory(current_position, current_velocity, qH, self.q0_dot)
                self.send_full_traj_msg(self.rck.joint_traj_ruckig)
                self.time_init = time.time()
                self.fsm_state = "HOMING"

        elif self.fsm_state == "HOMING":
            # if self.rck.is_trajectory_finished():
            if time.time() - self.time_init >= self.rck.joint_traj_ruckig.duration * (1/self.speed_scale) + 1:
                self.fsm_state = "IDLE_THROWING"
                self.command_published = False

        # elif self.fsm_state == "IDLE_THROWING":
        #     if self.command_published == False:
        #         exp_command_msg = PointStamped()
        #         exp_command_msg.header.stamp = self.get_clock().now().to_msg()
        #         exp_command_msg.point = Point(x=self.experiment_param[0],
        #                                         y=self.experiment_param[1],
        #                                         z=self.experiment_param[2])
        #         self.exp_command_pub.publish(exp_command_msg)
        #         self.get_logger().info("Published experiment_param")
        #         self.command_published = True

        #     if self.throw_target.get_positions() is not None:
        #         self.get_logger().info("Generating throw trajectory")
                
        #         # Generate THROW trajectory
        #         q_throw = self.throw_target.get_positions()
        #         q_throw_dot = self.throw_target.get_velocities()
        #         self.throw_target.set_positions(None)
        #         self.throw_target.set_velocities(None)

        #         self.rck.generate_trajectory(current_position,
        #                                         current_velocity,
        #                                         q_throw,
        #                                         q_throw_dot)
        #         traj_to_throw = self.rck.get_full_trajectory(list(self.joint_limits.keys()), self.get_clock().now().to_msg())
        #         duration_throw = self.rck.joint_traj_ruckig.duration

        #         # Generate SLOW trajectory
        #         delta_t_slow = 0.01  # [s]
        #         t = np.arange(0, delta_t_slow + self.dT, self.dT)
        #         q_slow_dotdot = - self.experiment_param[2] * q_throw_dot

        #         t_col = t[:, np.newaxis]
        #         q_slow_dot = q_throw_dot + q_slow_dotdot * t_col
        #         q_slow = q_throw + q_throw_dot * t_col + 0.5 * q_slow_dotdot * (t_col ** 2)

        #         traj_slow = JointTrajectory()
        #         traj_slow.joint_names = traj_to_throw.joint_names

        #         traj_slow.points = []
        #         for i in range(len(t)):
        #             p = JointTrajectoryPoint()
        #             p.positions = q_slow[i].tolist()
        #             p.velocities = q_slow_dot[i].tolist()
        #             p.accelerations = q_slow_dotdot.tolist()
        #             p.time_from_start = rclpy.duration.Duration(seconds=(duration_throw + float(t[i]) + self.dT)).to_msg()
        #             traj_slow.points.append(p)
    
        #         # Point with ZERO velocity at the end
        #         p = JointTrajectoryPoint()
        #         p.positions = (q_slow[-1] + q_slow_dot[-1] * self.dT + 0.5 * q_slow_dotdot * (self.dT ** 2)).tolist()
        #         p.velocities = [0.0] * len(q_slow_dot[-1])
        #         p.accelerations = [0.0] * len(q_slow_dotdot)
        #         p.time_from_start = rclpy.duration.Duration(
        #             seconds=(duration_throw + delta_t_slow + 2*self.dT)
        #         ).to_msg()
        #         traj_slow.points.append(p)

        #         # Stitching trajectories (THROW + SLOW)
        #         full_traj = JointTrajectory()
        #         full_traj.joint_names = traj_to_throw.joint_names
        #         full_traj.points = traj_to_throw.points + traj_slow.points
        #         full_traj.header.stamp = self.get_clock().now().to_msg()

        #         # Publish concatenated trajectory
        #         self.get_logger().info("About to throw")
        #         self.pub_traj.publish(full_traj)
        #         self.time_init = time.time()
        #         self.motion_duration = duration_throw + delta_t_slow
        #         self.fsm_state = "THROWING"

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
                
                # Generate THROW trajectory
                q_throw = self.throw_target.get_positions()
                q_throw_dot = self.throw_target.get_velocities()
                self.throw_target.set_positions(None)
                self.throw_target.set_velocities(None)

                self.rck.generate_trajectory(current_position,
                                                current_velocity,
                                                q_throw,
                                                q_throw_dot)
                traj_to_throw = self.rck.get_full_trajectory(list(self.joint_limits.keys()), self.get_clock().now().to_msg())
                duration_throw = self.rck.joint_traj_ruckig.duration

                # Generate SLOW trajectory
                self.delta_t_slow = 0.2  # [s]
                t = np.arange(0, self.delta_t_slow + self.dT, self.dT)
                q_slow_dotdot = - self.experiment_param[2] * q_throw_dot

                t_col = t[:, np.newaxis]
                q_slow_dot = q_throw_dot + q_slow_dotdot * t_col
                q_slow = q_throw + q_throw_dot * t_col + 0.5 * q_slow_dotdot * (t_col ** 2)

                traj_slow = JointTrajectory()
                traj_slow.joint_names = traj_to_throw.joint_names

                traj_slow.points = []
                for i in range(len(t)):
                    p = JointTrajectoryPoint()
                    p.positions = q_slow[i].tolist()
                    p.velocities = (np.array(q_slow_dot[i]) * self.speed_scale).tolist()
                    p.accelerations = (np.array(q_slow_dotdot) * self.speed_scale**2).tolist()
                    p.time_from_start = rclpy.duration.Duration(
                        seconds=(duration_throw + float(t[i]) + self.dT) / self.speed_scale
                    ).to_msg()
                    traj_slow.points.append(p)
                    
                self.rck.generate_trajectory(traj_slow.points[-1].positions,
                                                traj_slow.points[-1].velocities,
                                                self.q0, self.q0_dot, traj_slow.points[-1].accelerations)
                
                
                traj_to_home = self.rck.get_full_trajectory(list(self.joint_limits.keys()), self.get_clock().now().to_msg())
                
                last_slow_time = (
                    traj_slow.points[-1].time_from_start.sec
                    + traj_slow.points[-1].time_from_start.nanosec * 1e-9
                )

                # Adjust all points in traj_to_home
                for point in traj_to_home.points:
                    point.velocities = (np.array(point.velocities) * self.speed_scale).tolist()
                    point.accelerations = (np.array(point.accelerations) * self.speed_scale**2).tolist()
                    old_time = (
                        point.time_from_start.sec
                        + point.time_from_start.nanosec * 1e-9
                    )
                    new_time = (old_time / self.speed_scale) + last_slow_time + self.dT
                    point.time_from_start = rclpy.duration.Duration(
                        seconds=new_time
                    ).to_msg()
                duration_throw_to_home = self.rck.joint_traj_ruckig.duration

                # --- Apply slowdown to THROW part as well ---
                for point in traj_to_throw.points:
                    point.velocities = (np.array(point.velocities) * self.speed_scale).tolist()
                    point.accelerations = (np.array(point.accelerations) * self.speed_scale**2).tolist()
                    old_time = (
                        point.time_from_start.sec
                        + point.time_from_start.nanosec * 1e-9
                    )
                    point.time_from_start = rclpy.duration.Duration(
                        seconds=old_time / self.speed_scale
                    ).to_msg()

                # --- Stitching trajectories (THROW + SLOW) ---
                full_traj = JointTrajectory()
                full_traj.joint_names = traj_to_throw.joint_names
                full_traj.points = traj_to_throw.points + traj_slow.points + traj_to_home.points
                full_traj.header.stamp = self.get_clock().now().to_msg()

                # Publish concatenated trajectory
                self.get_logger().info("About to throw")
                self.pub_traj.publish(full_traj)
                self.time_init = time.time()
                self.motion_duration = (duration_throw + self.delta_t_slow) / self.speed_scale
                self.fsm_state = "THROWING"

        elif self.fsm_state == "THROWING":
            # gripper_delay_old = 50e-3
            gripper_delay = 150e-3
            # gripper_delay = 0
            # gripper_delay_old = 150e-3
            if time.time() > self.time_init + self.motion_duration - self.delta_t_slow - gripper_delay:
                time_start_release = self.get_clock().now().nanoseconds * 1e-9
                self.time_open_gripper = time_start_release
                if ACTIVATE_GRIPPER:
                    self.gripper_control.go_to(opening=85, speed=100, force=235, blocking_call=False)
                self.free_flight = True
                self.fsm_state = "SLOWING"

        elif self.fsm_state == "SLOWING":
            if np.linalg.norm(current_velocity) < 0.1:
                self.get_logger().info("FSM complete")
                self.fsm_state = "COMPLETE"

# ------------------------------------------------------------------------------------
# Data saving helpers
# ------------------------------------------------------------------------------------
def save_progress(filename, data):
    df = pd.DataFrame(data, columns=['pitch', 'speed', 'damping', 'throw', 'x', 'y', 'z', 'qx', 'qy', 'qz', 'qw', 'time_enter_flying'])
    df.to_csv(filename, index=False)

def save_trajectory(filename, data):
    df = pd.DataFrame(data, columns=['secs', 'x', 'y', 'z', 'qx', 'qy', 'qz', 'qw', 'time_enter_flying'])
    df.to_csv(filename, index=False)

# def save_gripper(filename, data):
#     df = pd.DataFrame(data, columns=['seq', 'secs', 'current', 'pos', 'object', 'fsm_state'])
#     df.to_csv(filename, index=False)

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
# Keyboard + plotting helpers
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
    except AttributeError:
        pass

def start_keyboard_listener():
    listener = keyboard.Listener(on_press=on_press)
    listener.start()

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

    # throws_per_param = 15
    throws_per_param = 2
    pitch_values = [[0.2, 0.8], [0.5]]
    speed_values = [[0.85, 1.15], [1.0]]
    damping_values = [[0.2, 1.4], [0.8]]

    mesh_experiment_param = []
    for i in range(len(pitch_values)):
        p, s, d = np.meshgrid(pitch_values[i], speed_values[i], damping_values[i], indexing='ij')
        mesh_experiment_param.append(np.vstack([p.ravel(), s.ravel(), d.ravel()]).T)
    mesh_experiment_param = np.vstack(mesh_experiment_param)

###############################################################################################################################

    # test_number = 5
    # # 1. 12180, camera ok, 60%
    # if test_number == 1:
    #     mesh_experiment_param = np.array([[0.191955910856794, 0.845977955428397, 0.918369101816513]])

    # # 2. 12360, camera ok   
    # if test_number == 2: 
    #     mesh_experiment_param = np.array([[0.824774774774775, 1.15238738738739, 0.4449549549549549]]) # with camera

    # # 3. 14180, camera ok, 60% 
    # if test_number == 3: 
    #     mesh_experiment_param = np.array([[0.239034530025521, 1.019014055719, 0.597987162824974]])

    # # 4. 14360, camera ok, 80%
    # if test_number == 4: 
    #     mesh_experiment_param = np.array([[0.662162162162162, 1.15, 1.13153153153153, ]]) 

    # # 5. 14360 transfer, 11 out of 11 success!!
    # if test_number == 5: 
    #     mesh_experiment_param = np.array([[0.849999975132002, 1.17280824103403, 0.436178818096356]])

##############################################################################################################################


    name_file = "experiment_progress"
    name_folder = "Robot_Throwing_Experiments"
    log_folder = f"log_{datetime.now().strftime('%y%m%d')}_{obj_com}_com_{mesh_experiment_param.shape[0]*throws_per_param}_throws"
    rosbag_folder = "log"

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
                
            print("Yeah")
            
            rosbag_process = subprocess.Popen(
                ["ros2", "bag", "record", "-o", os.path.join(trial_folder, rosbag_folder),
                 "/vrpn_client_node/com_bar/pose",
                 "/vrpn_client_node/com_bar/pose_com",
                 "/com_bar/pose_from_dynaarm",
                 "/vrpn_client_node/franka_base16/pose",
                 "/vrpn_client_node/darko_target_box/pose",
                 "/vrpn_client_node/darko_target_box/pose_from_franka_base16",
                 "/target_state",
                 "/robot_state",
                 "/real_trajectory",
                 "/joint_trajectory_controller/joint_trajectory",
                 "joint_states",
                 "target_state",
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

            print(f"\n===========================================")
            print(f"Experiment param number: {i+1}/{num_exp}")
            print(f"N throw for experiment: {j+1}/{throws_per_param}")
            print("Current experiment param:", experiment_param)
            print(f"===========================================\n")

            throwing_controller.experiment_param = experiment_param
            throwing_controller.fsm_state = "IDLE"
            throwing_controller.gripper_info = []
            throwing_controller.gripper_i = 0
            
            gripper_state = "wait"

            try:
                throwing_controller.deactivate_controller(['freedrive_controller'])
                throwing_controller.activate_controller(['joint_trajectory_controller'])
                throwing_controller.deactivate_controller(['freeze_controller'])
                while True:
                    rclpy.spin_once(throwing_controller)
                    if throwing_controller.fsm_state == "COMPLETE":
                        if throwing_controller.flight_traj:
                            objective_reached, _ = is_objective_reached(
                                throwing_controller.flight_traj[-1].pose, table_z, obj_lenght, obj_com)
                        else:
                            objective_reached = True
                            
                        if throwing_controller.flight_traj == [] or not objective_reached:
                            pass
                        else:
                            pose = throwing_controller.flight_traj[-1].pose
                            position = pose.position
                            orientation = pose.orientation
                            x, y, z = position.x, position.y, position.z
                            qx, qy, qz, qw = orientation.x, orientation.y, orientation.z, orientation.w
                            break

            except KeyboardInterrupt:
                throwing_controller.activate_controller(['freeze_controller'])
                throwing_controller.deactivate_controller(['joint_trajectory_controller'])
                pass

            finally:
                throwing_controller.activate_controller(['freeze_controller'])
                throwing_controller.deactivate_controller(['joint_trajectory_controller'])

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
                        new_row = [t,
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
                    if os.path.exists(os.path.join(trial_folder, rosbag_folder)):
                        shutil.rmtree(os.path.join(trial_folder, rosbag_folder))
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

    throwing_controller.destroy_node()
    rclpy.shutdown()

