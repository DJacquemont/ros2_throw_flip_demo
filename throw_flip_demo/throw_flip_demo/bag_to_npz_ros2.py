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
            # time_init = msg.header.stamp.sec + msg.header.stamp.nanosec / 1e9
            time_init = t / 1e9 
            break
    
    if time_init is None:
        raise ValueError("No messages found in '/robot_state' to extract the initial time.")
    
    return time_init

# def get_init_time(bag_path):
#     reader = SequentialReader()
#     reader.open(bag_path)
    
#     time_init = None
#     while reader.has_next():
#         topic, msg, t = reader.read_next()
#         if topic == '/robot_state':
#             time_init = msg.header.stamp.sec + msg.header.stamp.nanosec / 1e9
#             break
    
#     reader.close()
    
#     if time_init is None:
#         raise ValueError("No messages found in '/robot_state' to extract the initial time.")
    
#     return time_init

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
                print("time_start_throwing: ", time_start_throwing)
                
            if msg.data == "RELEASE" and time_releasing is None:
                time_releasing = t_sec - time_init
                time_enter_flying = t_sec + 0.2 - time_init
                        
            if msg.data == "TUBING" and time_tubing is None:
                time_tubing = t_sec - time_init
                
            if msg.data == "SLOWING" and time_slowing is None:
                time_slowing = t_sec - time_init
                print("time_slowing: ", time_slowing)
    
    # if time_start_throwing is None or time_releasing is None or time_enter_flying is None or time_tubing is None or time_slowing is None:
        # raise ValueError("One of the timepoints is missing")
    if time_start_throwing is None or time_slowing is None:
        raise ValueError("One of the timepoints is missing")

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

# def get_target_state(bag_path, time_start_throwing, time_slowing, time_init):
#     reader = open_bag(bag_path)
#     msg_type = get_message('sensor_msgs/msg/JointState')
    
#     target_state = []
#     target_state_time = []
    
#     while reader.has_next():
#         topic, msg_serialized, t = reader.read_next()
#         if topic == '/target_state':
#             t_sec = t / 1e9
#             t_elapsed = t_sec - time_init
#             msg = deserialize_message(msg_serialized, msg_type)
#             if t_elapsed >= time_start_throwing-0.1 and t_elapsed <= time_slowing+1.0:
#                 target_state_time.append(t_sec - time_init)
#                 target_state.append([
#                     msg.position,
#                     msg.velocity,
#                     msg.effort
#                 ])
#             elif t_elapsed > time_slowing+1.0:
#                 break

#     target_state = np.array(target_state).T
#     target_state_time = np.array(target_state_time)
    
#     return target_state, target_state_time

# def get_planner_waypoints(bag_path, time_start_throwing, time_slowing, time_init):
#     reader = SequentialReader()
#     reader.open(bag_path)
    
#     planner_waypoints = []
#     planner_waypoints_time = []
    
#     while reader.has_next():
#         topic, msg, t = reader.read_next()
#         if topic == '/joint_trajectory':
#             t_sec = t / 1e9
#             t_elapsed = t_sec - time_init
#             if t_elapsed >= time_start_throwing-0.1 and t_elapsed <= time_slowing+1.0:
#                 new_waypoint = msg.trajectory

#                 planner_waypoints_time.append([point.header.stamp.sec + point.header.stamp.nanosec / 1e9 - time_init for point in new_waypoint])
#                 planner_waypoints.append([
#                     [point.joint_data[0:7] for point in new_waypoint],
#                     [point.joint_data[7:14] for point in new_waypoint],
#                     [point.joint_data[14:21] for point in new_waypoint],
#                 ])
#             elif t_elapsed > time_slowing+1.0:
#                 break

#     planner_waypoints = np.array(planner_waypoints)
#     planner_waypoints_time = np.array(planner_waypoints_time)
    
#     reader.close()
#     return planner_waypoints, planner_waypoints_time

# def get_traj_ctrl(bag_path, time_start_throwing, time_slowing, time_init):
#     reader = SequentialReader()
#     reader.open(bag_path)
    
#     controller_trajectory = []
#     controller_trajectory_time = []
    
#     while reader.has_next():
#         topic, msg, t = reader.read_next()
#         if topic == '/real_trajectory':
#             t_sec = t / 1e9
#             t_elapsed = t_sec - time_init
#             if t_elapsed >= time_start_throwing-0.1 and t_elapsed <= time_slowing+1.0:
#                 controller_trajectory_time.append(msg.header.stamp.sec + msg.header.stamp.nanosec / 1e9 - time_init)
#                 controller_trajectory.append([
#                     msg.joint_state.position,
#                     msg.joint_state.velocity,
#                     msg.joint_state.effort
#                 ])
#             elif t_elapsed > time_slowing+1.0:
#                 break

#     controller_trajectory = np.array(controller_trajectory).T
#     controller_trajectory_time = np.array(controller_trajectory_time)
    
#     reader.close()
#     return controller_trajectory, controller_trajectory_time

# def get_trq_cmd(bag_path, time_start_throwing, time_slowing, time_init):
#     reader = SequentialReader()
#     reader.open(bag_path)
    
#     torques_command = []
#     torques_command_time = []
    
#     while reader.has_next():
#         topic, msg, t = reader.read_next()
#         if topic == '/torque_command':
#             t_sec = t / 1e9
#             t_elapsed = t_sec - time_init
#             if t_elapsed >= time_start_throwing-0.1 and t_elapsed <= time_slowing+1.0:
#                 torques_command_time.append(msg.header.stamp.sec + msg.header.stamp.nanosec / 1e9 - time_init)
#                 torques_command.append([
#                     msg.torque_command,
#                     msg.total_torque
#                 ])
#             elif t_elapsed > time_slowing+1.0:
#                 break

#     torques_command = np.array(torques_command).T
#     torques_command_time = np.array(torques_command_time)
    
#     reader.close()
#     return torques_command, torques_command_time

# def get_ctrl_cmd(bag_path, time_start_throwing, time_slowing, time_init):
#     reader = SequentialReader()
#     reader.open(bag_path)
    
#     controller_command = []
#     controller_command_time = []
    
#     while reader.has_next():
#         topic, msg, t = reader.read_next()
#         if topic == '/controller_command':
#             t_sec = t / 1e9
#             t_elapsed = t_sec - time_init
#             if t_elapsed >= time_start_throwing-0.1 and t_elapsed <= time_slowing+1.0:
#                 controller_command_time.append(msg.header.stamp.sec + msg.header.stamp.nanosec / 1e9 - time_init)
#                 controller_command.append([
#                     msg.joint_state.position,
#                     msg.joint_state.velocity,
#                     msg.joint_state.effort
#                 ])
#             elif t_elapsed > time_slowing+1.0:
#                 break

#     controller_command = np.array(controller_command).T
#     controller_command_time = np.array(controller_command_time)
    
#     reader.close()
#     return controller_command, controller_command_time

# def get_ctrl_gains(bag_path, time_start_throwing, time_slowing, time_init):
#     reader = SequentialReader()
#     reader.open(bag_path)
    
#     controller_gain = []
#     controller_gain_time = []
    
#     while reader.has_next():
#         topic, msg, t = reader.read_next()
#         if topic == '/controller_gain':
#             t_sec = t / 1e9
#             t_elapsed = t_sec - time_init
#             if t_elapsed >= time_start_throwing-0.1 and t_elapsed <= time_slowing+1.0:
#                 controller_gain_time.append(msg.header.stamp.sec + msg.header.stamp.nanosec / 1e9 - time_init)
#                 controller_gain.append([
#                     msg.joint_state.position,
#                     msg.joint_state.velocity,
#                 ])
#             elif t_elapsed > time_slowing+1.0:
#                 break

#     controller_gain = np.array(controller_gain).T
#     controller_gain_time = np.array(controller_gain_time)
    
#     reader.close()
#     return controller_gain, controller_gain_time

# def get_bar_position_tranformed(bag_path, time_start_throwing, time_slowing, time_init):
#     reader = SequentialReader()
#     reader.open(bag_path)
    
#     bar_transform_positions = []
#     bar_transform_quaternions = []
#     bar_transform_times = []
    
#     while reader.has_next():
#         topic, msg, t = reader.read_next()
#         if topic == '/vrpn_client_node/com_bar/pose_com':
#             t_sec = t / 1e9
#             t_elapsed = t_sec - time_init
#             if t_elapsed >= time_start_throwing-0.1 and t_elapsed <= time_slowing+1.0:
#                 bar_transform_times.append(t_sec - time_init)
#                 bar_transform_positions.append([msg.pose.position.x, msg.pose.position.y, msg.pose.position.z])
#                 bar_transform_quaternions.append([msg.pose.orientation.x, msg.pose.orientation.y, msg.pose.orientation.z, msg.pose.orientation.w])
#             elif t_elapsed > time_slowing+1.0:
#                 break

#     bar_transform_positions = np.array(bar_transform_positions).T
#     bar_transform_quaternions = np.array(bar_transform_quaternions).T
#     bar_transform_times = np.array(bar_transform_times)
    
#     reader.close()
#     return bar_transform_positions, bar_transform_quaternions, bar_transform_times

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

# def get_robot_base(bag_path, time_start_throwing, time_slowing, time_init):
#     reader = SequentialReader()
#     reader.open(bag_path)
    
#     robot_base_positions = []
#     robot_base_quaternions = []
#     robot_base_state_time = []
    
#     while reader.has_next():
#         topic, msg, t = reader.read_next()
#         if topic == '/vrpn_client_node/franka_base16/pose':
#             t_sec = t / 1e9
#             t_elapsed = t_sec - time_init
#             if t_elapsed >= time_start_throwing-0.1 and t_elapsed <= time_slowing+1.0:
#                 robot_base_state_time.append(t_sec - time_init)
#                 robot_base_positions.append([msg.pose.position.x, msg.pose.position.y, msg.pose.position.z])
#                 robot_base_quaternions.append([msg.pose.orientation.x, msg.pose.orientation.y, msg.pose.orientation.z, msg.pose.orientation.w])
#             elif t_elapsed > time_slowing+1.0:
#                 break

#     robot_base_positions = np.array(robot_base_positions).T
#     robot_base_quaternions = np.array(robot_base_quaternions).T
#     robot_base_state_time = np.array(robot_base_state_time)
    
#     reader.close()
#     return robot_base_positions, robot_base_quaternions, robot_base_state_time

# def get_ft_sensor_data(bag_path, time_start_throwing, time_slowing, time_init):
#     reader = SequentialReader()
#     reader.open(bag_path)
    
#     ft_sensor_data = []
#     ft_sensor_time = []
    
#     while reader.has_next():
#         topic, msg, t = reader.read_next()
#         if topic == '/ft_sensor/netft_data':
#             t_sec = t / 1e9
#             t_elapsed = t_sec - time_init
#             if t_elapsed >= time_start_throwing-0.1 and t_elapsed <= time_slowing+1.0:
#                 ft_sensor_time.append(t_sec - time_init)
#                 ft_sensor_data.append([msg.wrench.force.x, msg.wrench.force.y, msg.wrench.force.z, msg.wrench.torque.x, msg.wrench.torque.y, msg.wrench.torque.z])
#             elif t_elapsed > time_slowing+1.0:
#                 break

#     ft_sensor_data = np.array(ft_sensor_data).T
#     ft_sensor_time = np.array(ft_sensor_time)
    
#     reader.close()
#     return ft_sensor_data, ft_sensor_time

def bag_to_npz(root, bag_folder_name):
    bag_path = os.path.join(root, bag_folder_name)
    
    time_init = get_init_time(bag_path)

    # Get important timepoints for the throw
    time_start_throwing, _, _, _, time_slowing = get_timepoints(bag_path, time_init)

    # 1. Get robot state
    robot_state, robot_state_time = get_robot_state(bag_path, time_start_throwing, time_slowing, time_init)

    # 2. Get target state
    # target_state, target_state_time = get_target_state(bag_path, time_start_throwing, time_slowing, time_init)

    # 3. Get waypoints from planner
    # planner_waypoints, planner_waypoints_time = get_planner_waypoints(bag_path, time_start_throwing, time_slowing, time_init)

    # 4. Get trajectory seen by controller
    # controller_trajectory, controller_trajectory_time = get_traj_ctrl(bag_path, time_start_throwing, time_slowing, time_init)

    # 5. Get torques command
    # torques_command, torques_command_time = get_trq_cmd(bag_path, time_start_throwing, time_slowing, time_init)

    # 6. Get controller command
    # controller_command, controller_command_time = get_ctrl_cmd(bag_path, time_start_throwing, time_slowing, time_init)

    # 7. Get controller gain
    # controller_gain, controller_gain_time = get_ctrl_gains(bag_path, time_start_throwing, time_slowing, time_init)

    # 8. Get bar position transformed from optitrack
    # bar_transform_positions, bar_transform_quaternions, bar_transform_times = get_bar_position_tranformed(bag_path, time_start_throwing, time_slowing, time_init)

    # 9. Get bar position from optitrack
    bar_positions, bar_quaternions, bar_state_time = get_bar_position_raw(bag_path, time_start_throwing, time_slowing, time_init)

    # 10. Get robot base position from optitrack
    # robot_base_positions, robot_base_quaternions, robot_base_state_time = get_robot_base(bag_path, time_start_throwing, time_slowing, time_init)

    # 11. Get F/T sensor data
    if is_ft_sensor:
        # ft_sensor_data, ft_sensor_time = get_ft_sensor_data(bag_path, time_start_throwing, time_slowing, time_init)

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
    # Root Folder for logs
    # For ROS2, adjust your bag folder path accordingly
    bag_folder = os.path.join(os.path.dirname(__file__), "../") + 'analysis/log_251102_0.12_com_18_throws/Robot_Throwing_Experiments'
    
    if is_friction_modeling:
        bag_folder = bag_folder + 'Friction_Modeling/'
    
    db3_bags = []
    
    for root, dirs, files in os.walk(bag_folder):
        for file in files:
            if file.endswith('.db3'):
                db3_bags.append(os.path.join(root, file))
    
    count = len(db3_bags)
    print(f"Found {count} ROS2 bags (.db3 files)")
    
    # Process each bag
    
    count_processed = 0
    for bag_path in db3_bags:
        count_processed += 1
        bag_dir = os.path.dirname(bag_path)
        # Extract the parent directory name if needed, or adjust based on your bag_to_npz function
        bag_to_npz(bag_dir, "log.bag_0.db3")
        print(f"Processed: {count_processed}/{count} {bag_dir}")