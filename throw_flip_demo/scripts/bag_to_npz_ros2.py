import os
import sys
import numpy as np
from rosbag2_py import SequentialReader, StorageOptions, ConverterOptions
from rosidl_runtime_py.utilities import get_message
import sqlite3
from rclpy.serialization import deserialize_message
from throw_flip_demo_interfaces.msg import StampedJointState
from sensor_msgs.msg import JointState
from geometry_msgs.msg import PoseStamped

# Debug
import pdb

# Params
is_friction_modeling = False
is_ft_sensor = False

def open_bag(bag_path):
    storage_options = StorageOptions(uri=bag_path, storage_id='sqlite3')
    converter_options = ConverterOptions(input_serialization_format='cdr', output_serialization_format='cdr')
    reader = SequentialReader()
    reader.open(storage_options, converter_options)
    return reader

def get_init_time(bag_path):
    reader = open_bag(bag_path)
    
    time_init = None
    while reader.has_next():
        topic, msg, t = reader.read_next()
        if topic == '/robot_state':
            time_init = t / 1e9 
            break
    
    if time_init is None:
        raise ValueError("No messages found in '/robot_state' to extract the initial time.")
    
    return time_init

def get_timepoints(bag_path, time_init):
    reader = open_bag(bag_path)
    msg_type = get_message('std_msgs/msg/String')
    
    time_start_throwing = None
    time_releasing = None
    time_enter_flying = None    
    time_tubing = None
    time_slowing = None
    

    while reader.has_next():
        topic, msg_serialized, t = reader.read_next()
        if topic == '/fsm_state':
            t_sec = t / 1e9
            msg = deserialize_message(msg_serialized, msg_type)
            
            if msg.data == "THROWING" and time_start_throwing is None:
                time_start_throwing = t_sec - time_init
                
            if msg.data == "RELEASE" and time_releasing is None:
                time_releasing = t_sec - time_init
                time_enter_flying = t_sec + 0.2 - time_init
                        
            if msg.data == "TUBING" and time_tubing is None:
                time_tubing = t_sec - time_init
                
            if msg.data == "SLOWING" and time_slowing is None:
                time_slowing = t_sec - time_init
    
    assert(time_start_throwing is not None)
    assert(time_slowing is not None)

    return time_start_throwing, time_releasing, time_enter_flying, time_tubing, time_slowing

def get_robot_state(bag_path, time_start_throwing, time_slowing, time_init):
    reader = open_bag(bag_path)
    msg_type = get_message('throw_flip_demo_interfaces/msg/StampedJointState')
    
    robot_state = []
    robot_state_time = []
    
    while reader.has_next():
        topic, msg_serialized, t = reader.read_next()
        if topic == '/robot_state':
            t_sec = t / 1e9
            t_elapsed = t_sec - time_init
            msg = deserialize_message(msg_serialized, msg_type)
            if t_elapsed >= time_start_throwing-0.1 and t_elapsed <= time_slowing+1.0:
                robot_state_time.append(msg.header.stamp.sec + msg.header.stamp.nanosec / 1e9 - time_init)
                robot_state.append([
                    list(msg.joint_state.position),
                    list(msg.joint_state.velocity),
                    list(msg.joint_state.effort)
                ])
            elif t_elapsed > time_slowing+1.0:
                break

    robot_state = np.array(robot_state).T
    robot_state_time = np.array(robot_state_time)
    
    return robot_state, robot_state_time

def get_bar_position_raw(bag_path, time_start_throwing, time_slowing, time_init):
    reader = open_bag(bag_path)
    msg_type = get_message('geometry_msgs/msg/PoseStamped')
    
    bar_positions = []
    bar_quaternions = []
    bar_state_time = []
    
    while reader.has_next():
        topic, msg_serialized, t = reader.read_next()
        if topic == '/com_bar/pose_from_dynaarm':
            msg = deserialize_message(msg_serialized, msg_type)
            t_sec = t / 1e9
            t_elapsed = t_sec - time_init
            if t_elapsed >= time_start_throwing-0.1 and t_elapsed <= time_slowing+1.0:
                bar_state_time.append(t_sec - time_init)
                bar_positions.append([msg.pose.position.x, msg.pose.position.y, msg.pose.position.z])
                bar_quaternions.append([msg.pose.orientation.x, msg.pose.orientation.y, msg.pose.orientation.z, msg.pose.orientation.w])
            elif t_elapsed > time_slowing+1.0:
                break

    bar_positions = np.array(bar_positions).T
    bar_quaternions = np.array(bar_quaternions).T
    bar_state_time = np.array(bar_state_time)
    
    return bar_positions, bar_quaternions, bar_state_time

def bag_to_npz(root, bag_folder_name):
    bag_path = os.path.join(root, bag_folder_name)
    
    time_init = get_init_time(bag_path)

    time_start_throwing, _, _, _, time_slowing = get_timepoints(bag_path, time_init)

    robot_state, robot_state_time = get_robot_state(bag_path, time_start_throwing, time_slowing, time_init)

    bar_positions, bar_quaternions, bar_state_time = get_bar_position_raw(bag_path, time_start_throwing, time_slowing, time_init)

    if is_ft_sensor:
        # ft_sensor_data, ft_sensor_time = get_ft_sensor_data(bag_path, time_start_throwing, time_slowing, time_init)

        np.savez(os.path.join(root, "log.npz"),
            time_start_throwing = time_start_throwing,
            # time_releasing = time_releasing,
            time_slowing = time_slowing,
            # time_tubing = time_tubing,
            robot_state = robot_state,
            robot_state_time = robot_state_time,
            # target_state = target_state,
            # target_state_time = target_state_time,
            # planner_waypoints = planner_waypoints,
            # planner_waypoints_time = planner_waypoints_time,
            # controller_trajectory = controller_trajectory,
            # controller_trajectory_time = controller_trajectory_time,
            # torques_command = torques_command,
            # torques_command_time = torques_command_time,
            # controller_command = controller_command,
            # controller_command_time = controller_command_time,
            # controller_gain = controller_gain,
            # controller_gain_time = controller_gain_time,
            # bar_transform_positions = bar_transform_positions,
            # bar_transform_quaternions = bar_transform_quaternions,
            # bar_transform_time = bar_transform_times,
            bar_positions = bar_positions,
            bar_quaternions = bar_quaternions,
            bar_state_time = bar_state_time,
            # robot_base_positions = robot_base_positions,
            # robot_base_quaternions = robot_base_quaternions,
            # robot_base_state_time = robot_base_state_time,
            # ft_sensor_data = ft_sensor_data,
            # ft_sensor_time = ft_sensor_time
        )
    else:
        # 12. Convert to npz file
        np.savez(os.path.join(root, "log.npz"),
            time_start_throwing = time_start_throwing,
            # time_releasing = time_releasing,
            time_slowing = time_slowing,
            # time_tubing = time_tubing,
            robot_state = robot_state,
            robot_state_time = robot_state_time,
            # target_state = target_state,
            # target_state_time = target_state_time,
            # planner_waypoints = planner_waypoints,
            # planner_waypoints_time = planner_waypoints_time,
            # controller_trajectory = controller_trajectory,
            # controller_trajectory_time = controller_trajectory_time,
            # torques_command = torques_command,
            # torques_command_time = torques_command_time,
            # controller_command = controller_command,
            # controller_command_time = controller_command_time,
            # controller_gain = controller_gain,
            # controller_gain_time = controller_gain_time,
            # bar_transform_positions = bar_transform_positions,
            # bar_transform_quaternions = bar_transform_quaternions,
            # bar_transform_time = bar_transform_times,
            bar_positions = bar_positions,
            bar_quaternions = bar_quaternions,
            bar_state_time = bar_state_time,
            # robot_base_positions = robot_base_positions,
            # robot_base_quaternions = robot_base_quaternions,
            # robot_base_state_time = robot_base_state_time
        )

if __name__ == "__main__":
    bag_folder = os.path.join(os.path.dirname(__file__), "../") + 'analysis/log_251104_0.12_com_18_throws/Robot_Throwing_Experiments'
    
    if is_friction_modeling:
        bag_folder = bag_folder + 'Friction_Modeling/'
    
    db3_bags = []
    
    for root, dirs, files in os.walk(bag_folder):
        for file in files:
            if file.endswith('.db3'):
                db3_bags.append(os.path.join(root, file))
    
    count = len(db3_bags)
    print(f"Found {count} ROS2 bags (.db3 files)")
    
    count_processed = 0
    for bag_path in db3_bags:
        count_processed += 1
        bag_dir = os.path.dirname(bag_path)
        bag_to_npz(bag_dir, "log_0.db3")
        print(f"Processed: {count_processed}/{count} {bag_dir}")