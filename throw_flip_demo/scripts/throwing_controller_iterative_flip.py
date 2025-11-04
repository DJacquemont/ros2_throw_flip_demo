import time
import sys
import math
import numpy as np
import scipy.sparse
import rclpy
import rospkg
import scipy.interpolate
import pandas as pd
import os
import threading
from pynput import keyboard
import matplotlib.pyplot as plt
import subprocess

from throw_flip_demo.utils import is_objective_reached
from throw_flip_demo.models import Models, model_subset
from model_plot import extract_parameters
from bag_to_npz_ros2 import bag_to_npz
from throw_flip_demo.class_throwing_controller import ThrowingController, ACTIVATE_GRIPPER

from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
from geometry_msgs.msg import PointStamped, Point
from std_msgs.msg import String


class run_fsm:
    def run(self):
        global gripper_state
        current_time_ros = self.get_clock().now()

        if ACTIVATE_GRIPPER:
            self.gripper_info.append([
                self.gripper_i,
                current_time_ros.nanoseconds * 1e-9,
                self.gripper_control.current(),
                self.gripper_control.opening(),
                self.gripper_control.object_detected(),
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
            self.rck.generate_trajectory(current_position, current_velocity, self.q_grasping, self.q0_dot)
            self.send_full_traj_msg(self.rck.joint_traj_ruckig)
            self.time_init = time.time()

            self.fsm_state = "GRASP_POSE"

        elif self.fsm_state == "GRASP_POSE":
            if time.time() - self.time_init >= self.rck.joint_traj_ruckig.duration + 0.5:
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
                self.rck.generate_trajectory(current_position, current_velocity, self.q0, self.q0_dot)
                self.send_full_traj_msg(self.rck.joint_traj_ruckig)
                self.fsm_state = "HOMING"

        elif self.fsm_state == "HOMING":
            if self.rck.is_trajectory_finished():
                self.fsm_state = "IDLE_THROWING"
                self.command_published = False
                
        elif self.fsm_state == "IDLE_THROWING":
            if self.command_published == False:
                exp_command_msg = PointStamped()
                exp_command_msg.header.stamp = self.get_clock().now().to_msg()
                exp_command_msg.point = Point(x=self.experiment_param['pitch'].values[0],
                                                y=self.experiment_param['speed'].values[0],
                                                z=self.experiment_param['damping'].values[0])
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
                delta_t_slow = 0.01  # [s]
                t = np.arange(0, delta_t_slow + self.dT, self.dT)
                q_slow_dotdot = - self.experiment_param['damping'].values[0] * q_throw_dot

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
                    p.accelerations = q_slow_dotdot.tolist()
                    p.time_from_start = rclpy.duration.Duration(seconds=(duration_throw + float(t[i]) + self.dT)).to_msg()
                    traj_slow.points.append(p)
    
                # Point with ZERO velocity at the end
                p = JointTrajectoryPoint()
                p.positions = (q_slow[-1] + q_slow_dot[-1] * self.dT + 0.5 * q_slow_dotdot * (self.dT ** 2)).tolist()
                p.velocities = [0.0] * len(q_slow_dot[-1])
                p.accelerations = [0.0] * len(q_slow_dotdot)
                p.time_from_start = rclpy.duration.Duration(
                    seconds=(duration_throw + delta_t_slow + 2*self.dT)
                ).to_msg()
                traj_slow.points.append(p)

                # Stitching trajectories (THROW + SLOW)
                full_traj = JointTrajectory()
                full_traj.joint_names = traj_to_throw.joint_names
                full_traj.points = traj_to_throw.points + traj_slow.points
                full_traj.header.stamp = self.get_clock().now().to_msg()

                # Publish concatenated trajectory
                self.get_logger().info("About to throw")
                self.pub_traj.publish(full_traj)
                self.time_init = time.time()
                self.motion_duration = duration_throw + delta_t_slow
                self.fsm_state = "THROWING"

        elif self.fsm_state == "THROWING":
            gripper_delay_old = 50e-3
            if (time.time() - (self.time_init + self.motion_duration)) > -gripper_delay_old:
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




## --------------- KEY LISTENER --------------- ##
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
    with keyboard.Listener(on_press=on_press) as listener:
        listener.join()


## --------------- MAIN --------------- ##
if __name__ == '__main__':
    
    listener_thread = threading.Thread(target=start_keyboard_listener, daemon=True)
    listener_thread.start()

    save_state = "wait"
    gripper_state = "wait"
    flight_traj = []
    obj_lenght = 0.24 #[m]
    obj_com = 0.12
    table_z = -0.18 #[m] ACCORDING TO OPTITRACK!
    target = None

    n_repeat = 3 # number of trials per command
    max_iteration = 20 # number of commands to be probed
    restart = False
    
    rclpy.init()
    throwing_controller = ThrowingController(obj_com=obj_com, run_fsm=run_fsm)

    experiment_folder = os.path.join(os.path.dirname(__file__), "../") + 'analysis/log_251104_0.12_com_18_throws/Robot_Throwing_Experiments'

    # Prepare csv file for iterative learning
    model_name = "Delaunay"
    support_set = "Simplex"
    # support_set = "Full"
    model_class = '2'
    desired_x = 1.2
    desired_theta = 360
    bool_transfer = False
    prev_dict = {}
    iter_df = pd.DataFrame(columns=['i', 'j', 'damping', 'pitch', 'speed', 'x_land', 'theta_land', 'error_x', 'error_theta', 'avg_error_x', 'avg_error_theta'])
    iter_folder = experiment_folder + f'/Iterative'
    os.makedirs(iter_folder, exist_ok=True)
    # add a timestamp to the csv file as unique identcifier
    if bool_transfer:
        iter_name_string = f'/transfer_learning_{model_name}_{support_set}_{model_class}_{desired_x}_{desired_theta}'
    else:   
        iter_name_string = f'/iterative_learning_{model_name}_{support_set}_{model_class}_{desired_x}_{desired_theta}'
    iter_name_string += time.strftime("_%Y%m%d-%H%M%S") 

    iter_csv_name = iter_folder + iter_name_string + '.csv'
    iter_df.to_csv(iter_csv_name, index=False)
    iter_full_df_folder = iter_folder + f'/full_df'
    os.makedirs(iter_full_df_folder, exist_ok=True)
    iter_full_df_csv_name = iter_full_df_folder + iter_name_string + '_full.csv'
    iter_commands = []
    iter_poses = []
    iter_errors = []   

    if bool_transfer:
        df = pd.read_csv(experiment_folder + '/landing_pose.csv')
    else:
        df = pd.read_csv(experiment_folder + '/landing_pose.csv')

    df = model_subset(df, subset=support_set)
    df = df.groupby(['damping','pitch', 'speed']).mean().reset_index()
    models = Models(df, type=model_name)

    if model_class == '1':
        model_iterative = models.m1
    elif model_class == '2':
        model_iterative = models.m2
    else:
        raise NotImplementedError

    columns = ['x_land', 'theta_land']
    target = pd.DataFrame([np.array([desired_x, desired_theta])], columns=columns)
    target_threshold = np.array([0.05, 45]) # 0.25pi rad = 45 degrees
    
    i = j = 0
    df_iterative = pd.DataFrame(columns=list(df.columns) + ['i', 'j'])

    print("df_iterative: ", df_iterative)

    while i < max_iteration:
        iter_poses.append([])
        iter_errors.append([])
        if j == 0:
            # Get experiment command
            df = df.groupby(['damping','pitch', 'speed']).mean().reset_index()
            if i > 0:
                print(df)
            model_iterative.retrain(df)
            print("\nExperiment param number: " + str(i + 1) + "/" + str(max_iteration) + "(max)")
            if i == 0:
                experiment_param, cur_neighbors = model_iterative.inverse_predict(target, df, dict_prev=None,             
                                                                                  bool_transfer=bool_transfer, 
                                                                                  i_iter=i, df_iter=df_iterative)
            else:
                experiment_param, cur_neighbors = model_iterative.inverse_predict(target, df, dict_prev=prev_dict,
                                                                                  bool_transfer=bool_transfer,
                                                                                  i_iter=i, df_iter=df_iterative)
            # Update prev_dict
            prev_dict['nearest_commands'] = cur_neighbors['nearest_commands']
            prev_dict['nearest_poses'] = cur_neighbors['nearest_poses']
            prev_dict['trial_command'] = np.array([experiment_param['damping'], experiment_param['pitch'], experiment_param['speed']]).squeeze()
            if model_name == "Delaunay":
                expected_result = model_iterative.predict(experiment_param, df_desired_pose=target)
            else:
                expected_result = model_iterative.predict(experiment_param)
                print("Experiment param: " + experiment_param.to_string(index=False, header=False))
                print("Expected pose: " + expected_result.to_string(index=False, header=False))
            print("Desired pose: " + target.to_string(index=False, header=False))

            print()
            model_iterative.results("Experiment", plot = True, print_result=True, margin=None, desired_pose=target)


        # df_iterative = pd.DataFrame(columns=df.columns)
        if j < n_repeat:
            trial_folder = experiment_folder + f"/Iterative/Iteration{i+1}/Throw{j+1}"
            os.makedirs(trial_folder, exist_ok=True)
            rosbag_folder = "log"

            # Start rosbag recording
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

            print("N throw for experiment: " + str(j + 1) + "/" + str(n_repeat))

            # Set the experiment parameters to the throwing controller
            flight_traj = []
            throwing_controller.experiment_param = experiment_param
            throwing_controller.fsm_state = "IDLE"
            throwing_controller.gripper_info = []
            throwing_controller.gripper_i = 0
            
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

            save_state = "wait"

            bag_to_npz(trial_folder, rosbag_folder)
            data = np.load(os.path.join(trial_folder, 'log.npz'))
            data_parameter = [experiment_param.iloc[0]['pitch'], experiment_param.iloc[0]['speed'], experiment_param.iloc[0]['damping']] 
            df_new = extract_parameters(data, data_parameter, obj_com, plot=False, prediction_height=None)
            result_pose = df_new[['x_land', 'theta_land']].values
            error = result_pose - target.values

            print("Result pose: " + df_new[['x_land', 'theta_land']].to_string(index=False, header=False), "Error: " + str(error))
                
            print("Press S to save and D to delete data of current throw")
            while True:                
                if save_state == "save":
                    iter_poses[i].append(result_pose.squeeze())
                    iter_errors[i].append(error.squeeze())
                    print("Data saved")
                    if not bool_transfer: # if not transfer learning, add the new data to the df
                        df = pd.concat([df, df_new], ignore_index=True)
                    df_new_ij = pd.concat([pd.DataFrame([[i, j]], columns=['i', 'j']), df_new], axis=1)
                    df_iterative = pd.concat([df_iterative, df_new_ij], ignore_index=True)
                    # Save the df_iterative to csv
                    df_iterative.to_csv(iter_full_df_csv_name, index=False)
                    # prepare one row for iter_df
                    if j == n_repeat-1:
                        mean_error = np.mean(np.abs(np.array(iter_errors[i])), axis=0).ravel()
                    else:
                        mean_error = [0, 0]
                    iter_df_row = pd.DataFrame([[i, j, 
                                                 experiment_param['damping'].values[0], 
                                                 experiment_param['pitch'].values[0], 
                                                 experiment_param['speed'].values[0], 
                                                 result_pose[0][0], 
                                                 result_pose[0][1], 
                                                 error[0][0], 
                                                 error[0][1], 
                                                 mean_error[0],
                                                 mean_error[1]]], columns=iter_df.columns)
                    iter_df = pd.concat([iter_df, iter_df_row], ignore_index=True)
                    # Save progress to csv with the previously defined unique identifier
                    iter_df.to_csv(iter_csv_name, index=False)
                    j += 1
                    break

                elif save_state == "delete":
                    print("Data NOT saved")
                    break


            # Stop controller when ROS is stopped
            if not rclpy.ok():
                break
        else:
            print("Iteration finished")
            # Save progress to csv, with time as unique identifier
            average_pose_deg = np.mean(np.array(iter_poses[i]), axis=0)
            average_pose_rad = np.array([average_pose_deg[0], average_pose_deg[1]*np.pi/180])
            prev_dict['trial_pose'] = average_pose_rad
            average_error = np.mean(np.abs(np.array(iter_errors[i])), axis=0)
            print("Average pose: ", np.mean(np.array(iter_poses[i]), axis=0))
            print("Average error: ", average_error)
            j = 0
            i += 1