from rosbag2_py import SequentialReader, StorageOptions, ConverterOptions
from rosidl_runtime_py.utilities import get_message
from rclpy.serialization import deserialize_message
from sensor_msgs.msg import JointState
from control_msgs.msg import JointTrajectoryControllerState
import os
import matplotlib.pyplot as plt
import numpy as np
from throw_flip_demo.robot_utils import RobotUtils

def open_bag(bag_path):
    storage_options = StorageOptions(uri=bag_path, storage_id='sqlite3')
    converter_options = ConverterOptions(input_serialization_format='cdr', output_serialization_format='cdr')
    reader = SequentialReader()
    reader.open(storage_options, converter_options)
    return reader

def get_reference_and_feedback_controller(bag_path):
    """Extract timestamps, reference positions, and feedback positions 
    from a ROS2 bag containing JointTrajectoryControllerState messages."""
    reader = open_bag(bag_path)
    msg_type = get_message('control_msgs/msg/JointTrajectoryControllerState')

    timestamps = []
    reference_positions = []
    feedback_positions = []

    while reader.has_next():
        topic, msg_serialized, t = reader.read_next()
        if topic == '/joint_trajectory_controller/controller_state':
            msg = deserialize_message(msg_serialized, msg_type)

            timestamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
            timestamps.append(timestamp)

            reference_positions.append(list(msg.reference.positions))
            feedback_positions.append(list(msg.feedback.positions))

    data = {
        "time": timestamps,
        "reference_positions": reference_positions,
        "feedback_positions": feedback_positions,
    }

    return data


def get_reference_traj(bag_path):
    reader = open_bag(bag_path)
    msg_type = get_message('trajectory_msgs/msg/JointTrajectory')

    chunks = []

    while reader.has_next():
        topic, msg_serialized, t = reader.read_next()
        if topic == '/joint_trajectory_controller/joint_trajectory':
            msg = deserialize_message(msg_serialized, msg_type)

            traj_start_time = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9

            time = []
            positions = []
            for pt in msg.points:
                t_point = traj_start_time + (pt.time_from_start.sec + pt.time_from_start.nanosec * 1e-9)
                time.append(t_point)
                positions.append(list(pt.positions))

            chunks.append({
                'time': time,
                'reference_positions': positions
            })

    return chunks


def get_debug_signals(bag_path):
    """
    Extracts timestamps and data from:
      - /debug/open_gripper  [throw_flip_demo_interfaces/msg/BoolStamped]
      - /debug/trajectory_state [throw_flip_demo_interfaces/msg/Int32Stamped]
    """
    reader = open_bag(bag_path)
    bool_msg_type = get_message('throw_flip_demo_interfaces/msg/BoolStamped')
    int_msg_type = get_message('throw_flip_demo_interfaces/msg/Int32Stamped')

    gripper_time = []
    gripper_value = []

    traj_time = []
    traj_value = []

    while reader.has_next():
        topic, msg_serialized, t = reader.read_next()

        # Open gripper signal
        if topic == '/debug/open_gripper':
            msg = deserialize_message(msg_serialized, bool_msg_type)
            timestamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
            gripper_time.append(timestamp)
            gripper_value.append(msg.data)

        # Trajectory state signal
        elif topic == '/debug/trajectory_state':
            msg = deserialize_message(msg_serialized, int_msg_type)
            timestamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
            traj_time.append(timestamp)
            traj_value.append(msg.data)

    data = {
        "gripper": {
            "time": gripper_time,
            "value": gripper_value,
        },
        "trajectory_state": {
            "time": traj_time,
            "value": traj_value,
        },
    }

    return data



def convert_to_cartesian(positions_list, robot_utils):
    """
    Convert a list of joint positions to Cartesian space.
    Returns: cartesian_positions (list of [x, y, z] coordinates)
    """
    cartesian_positions = []
    for joint_pos in positions_list:
        R, position = robot_utils.forward_kinematic(np.array(joint_pos))
        cartesian_positions.append(position)
    return np.array(cartesian_positions)


def extract_bag_data(bag_path):
    """Extract all relevant data from a ROS2 bag in a single pass.
    
    Returns a dictionary containing:
    - controller_state: timestamps, reference_positions, feedback_positions, 
                       reference_velocities, feedback_velocities
    - trajectory_chunks: list of trajectory segments
    - debug_signals: gripper and trajectory_state data
    """
    reader = open_bag(bag_path)
    
    # Get message types
    controller_msg_type = get_message('control_msgs/msg/JointTrajectoryControllerState')
    joint_msg_type = get_message('sensor_msgs/msg/JointState')
    trajectory_msg_type = get_message('trajectory_msgs/msg/JointTrajectory')
    bool_msg_type = get_message('throw_flip_demo_interfaces/msg/BoolStamped')
    int_msg_type = get_message('throw_flip_demo_interfaces/msg/Int32Stamped')
    
    # Controller state data
    timestamps = []
    reference_positions = []
    feedback_positions = []
    reference_velocities = []
    feedback_velocities = []
    reference_accelerations = []
    
    # joint feedback
    feedback_joint_time = []
    feedback_joint_positions = []
    feedback_joint_velocities = []
    feedback_joint_efforts = []
    
    # Trajectory chunks
    trajectory_chunks = []
    
    # Debug signals
    gripper_time = []
    gripper_value = []
    traj_time = []
    traj_value = []
    
    # Single pass through the bag
    while reader.has_next():
        topic, msg_serialized, t = reader.read_next()
        
        # Controller state
        if topic == '/joint_trajectory_controller/controller_state':
            msg = deserialize_message(msg_serialized, controller_msg_type)
            timestamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
            timestamps.append(timestamp)
            reference_positions.append(list(msg.reference.positions))
            feedback_positions.append(list(msg.feedback.positions))
            reference_velocities.append(list(msg.reference.velocities))
            feedback_velocities.append(list(msg.feedback.velocities))
            reference_accelerations.append(list(msg.reference.accelerations))
        
        elif topic == '/joint_states':
            msg = deserialize_message(msg_serialized, joint_msg_type)
            timestamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
            feedback_joint_time.append(timestamp)
            feedback_joint_positions.append(list(msg.position))
            feedback_joint_velocities.append(list(msg.velocity))
            feedback_joint_efforts.append(list(msg.effort))
        
        # Trajectory reference
        elif topic == '/joint_trajectory_controller/joint_trajectory':
            msg = deserialize_message(msg_serialized, trajectory_msg_type)
            traj_start_time = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
            time = []
            positions = []
            velocities = []
            accelerations = []
            for pt in msg.points:
                t_point = traj_start_time + (pt.time_from_start.sec + pt.time_from_start.nanosec * 1e-9)
                time.append(t_point)
                positions.append(list(pt.positions))
                velocities.append(list(pt.velocities))
                accelerations.append(list(pt.accelerations))
            trajectory_chunks.append({
                'time': time,
                'reference_positions': positions,
                'reference_velocities': velocities,
                'reference_accelerations': accelerations
            })
            
        
        # Debug: open gripper
        elif topic == '/debug/open_gripper':
            msg = deserialize_message(msg_serialized, bool_msg_type)
            timestamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
            gripper_time.append(timestamp)
            gripper_value.append(msg.data)
        
        # Debug: trajectory state
        elif topic == '/debug/trajectory_state':
            msg = deserialize_message(msg_serialized, int_msg_type)
            timestamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
            traj_time.append(timestamp)
            traj_value.append(msg.data)
    
    return {
        "controller_state": {
            "time": timestamps,
            "reference_positions": reference_positions,
            "feedback_positions": feedback_positions,
            "reference_velocities": reference_velocities,
            "feedback_velocities": feedback_velocities,
            "reference_accelerations":reference_accelerations
        },
        "joints_feedback": {
            "time": feedback_joint_time,
            "feedback_joint_positions": feedback_joint_positions,
            "feedback_joint_velocities": feedback_joint_velocities,
            "feedback_joint_efforts": feedback_joint_efforts,
        },
        "trajectory_chunks": trajectory_chunks,
        "debug_signals": {
            "gripper": {
                "time": gripper_time,
                "value": gripper_value,
            },
            "trajectory_state": {
                "time": traj_time,
                "value": traj_value,
            }
        }
    }


# def plot_trajectory_comparison_cartesian(data_ctrl, data_ref_traj, robot_utils, data_debug, 
#                                         t_start_rel=None, t_end_rel=None, plot_y=False, align_to_throw=True, time_delta_throw=2.5):
#     """
#     Plot reference and feedback positions in Cartesian space with debug signals.
#     Compares controller data and trajectory chunks.
    
#     Args:
#         data_ctrl: Controller state data
#         data_ref_traj: Reference trajectory chunks
#         robot_utils: Robot utilities for forward kinematics
#         data_debug: Debug signals (gripper and trajectory state)
#         t_start_rel: Start time relative to data start (seconds). If None, uses data minimum.
#         t_end_rel: End time relative to data start (seconds). If None, uses data maximum.
#         plot_y: If True, plot Y axis. If False, only plot X and Z.
#     """
#     # Convert controller data to Cartesian
#     ctrl_cart_ref = convert_to_cartesian(data_ctrl["reference_positions"], robot_utils)
#     ctrl_cart_fb = convert_to_cartesian(data_ctrl["feedback_positions"], robot_utils)
#     ctrl_time = np.array(data_ctrl["time"])
    
#     # Get absolute time range and convert to relative times
#     all_times = list(ctrl_time)
#     for chunk in data_ref_traj:
#         all_times.extend(chunk['time'])
#     all_times = np.array(all_times)
    
#     time_min = np.min(all_times)
#     time_max = np.max(all_times)
    
#     # Convert controller times to relative
#     ctrl_time_rel = ctrl_time - time_min
    
#     # Convert debug signal times to relative
#     gripper_time_rel = np.array(data_debug["gripper"]["time"]) - time_min
#     gripper_value = np.array(data_debug["gripper"]["value"])
    
#     traj_state_time_rel = np.array(data_debug["trajectory_state"]["time"]) - time_min
#     traj_state_value = np.array(data_debug["trajectory_state"]["value"])
    
#     # --- Automatic alignment to THROW state ---
#     if align_to_throw:
#         # Find first occurrence of THROW (state == 1)
#         throw_indices = np.where(traj_state_value == 1)[0]
#         if len(throw_indices) > 0:
#             throw_start_rel = traj_state_time_rel[throw_indices[0]]
#             t_start_rel = max(0.0, throw_start_rel - 0.2)
#             t_end_rel = t_start_rel + time_delta_throw
#             print(f"[Auto alignment] THROW starts at {throw_start_rel:.3f}s → "
#                   f"t_start_rel={t_start_rel:.3f}s, t_end_rel={t_end_rel:.3f}s")
#         else:
#             print("[Auto alignment] No THROW state found — using default time range.")
#     # ------------------------------------------------------
    
#     if t_start_rel is None:
#         t_start_rel = 0.0
#     if t_end_rel is None:
#         t_end_rel = time_max - time_min
    
#     print(f"Plotting time window: {t_start_rel:.3f}s to {t_end_rel:.3f}s (duration: {t_end_rel - t_start_rel:.3f}s)")
#     print(f"Full data relative time range: 0.000s to {time_max - time_min:.3f}s")
    
#     # Filter controller data by relative time window
#     t_start_abs = time_min + t_start_rel
#     t_end_abs = time_min + t_end_rel
    
#     mask_ctrl = (ctrl_time >= t_start_abs) & (ctrl_time <= t_end_abs)
#     ctrl_time_filtered = ctrl_time_rel[mask_ctrl]
#     ctrl_cart_ref_filtered = ctrl_cart_ref[mask_ctrl]
#     ctrl_cart_fb_filtered = ctrl_cart_fb[mask_ctrl]
    
#     print(f"Controller points in window: {np.sum(mask_ctrl)}")
    
#     # Filter debug signals by time window
#     mask_gripper = (gripper_time_rel >= t_start_rel) & (gripper_time_rel <= t_end_rel)
#     gripper_time_filtered = gripper_time_rel[mask_gripper]
#     gripper_value_filtered = gripper_value[mask_gripper]
    
#     mask_traj_state = (traj_state_time_rel >= t_start_rel) & (traj_state_time_rel <= t_end_rel)
#     traj_state_time_filtered = traj_state_time_rel[mask_traj_state]
#     traj_state_value_filtered = traj_state_value[mask_traj_state]
    
#     # Find first gripper opening (false to true transition) in window
#     gripper_open_time = None
#     for i in range(1, len(gripper_value_filtered)):
#         if not gripper_value_filtered[i-1] and gripper_value_filtered[i]:
#             gripper_open_time = gripper_time_filtered[i]
#             print(f"Gripper opens at t={gripper_open_time:.3f}s (relative)")
#             break
    
#     # Find first SLOW state (state 2) transition in window
#     slow_state_time = None
#     for i in range(1, len(traj_state_value_filtered)):
#         if traj_state_value_filtered[i] == 2 and traj_state_value_filtered[i-1] != 2:
#             slow_state_time = traj_state_time_filtered[i]
#             print(f"SLOW state starts at t={slow_state_time:.3f}s (relative)")
#             break
    
#     # Calculate time delta
#     time_delta = None
#     if gripper_open_time is not None and slow_state_time is not None:
#         time_delta = slow_state_time - gripper_open_time
#         print(f"Time delta (SLOW - Gripper Open): {time_delta:.3f}s")
    
#     # Convert trajectory chunks to Cartesian and filter by relative time window
#     chunks_cart = []
#     for chunk_idx, chunk in enumerate(data_ref_traj):
#         chunk_time = np.array(chunk['time'])
#         chunk_time_rel = chunk_time - time_min
#         mask_chunk = (chunk_time >= t_start_abs) & (chunk_time <= t_end_abs)
        
#         if np.any(mask_chunk):  # Only include chunks with data in the window
#             # Filter positions first, then convert to Cartesian
#             filtered_positions = [chunk["reference_positions"][i] for i in range(len(chunk["reference_positions"])) if mask_chunk[i]]
#             chunk_cart = convert_to_cartesian(filtered_positions, robot_utils)
#             chunks_cart.append({
#                 'time': chunk_time_rel[mask_chunk],
#                 'positions': chunk_cart
#             })
#             print(f"Trajectory chunk {chunk_idx}: {np.sum(mask_chunk)} points in window")
    
#     # Determine which axes to plot
#     if plot_y:
#         coords = ['X', 'Y', 'Z']
#         axis_indices = [0, 1, 2]
#         n_plots = 3
#     else:
#         coords = ['X', 'Z']
#         axis_indices = [0, 2]
#         n_plots = 2
    
#     # Create subplots
#     fig, axes = plt.subplots(n_plots, 1, figsize=(14, 4*n_plots))
#     if n_plots == 1:
#         axes = [axes]  # Make it iterable
    
#     # Define colors for trajectory states (0, 1, 2, 3)
#     state_colors = {
#         0: ('lightblue', 'IDLE'),
#         1: ('lightgreen', 'THROW'),
#         2: ('lightpink', 'SLOW'),
#         3: ('lightcoral', 'HOMING')
#     }
    
#     colors = plt.cm.tab10(np.linspace(0, 1, len(chunks_cart)))
    
#     # Build trajectory state regions (consolidate consecutive same-state periods)
#     state_regions = []
#     if len(traj_state_time_filtered) > 0:
#         current_state = traj_state_value_filtered[0]
#         region_start = traj_state_time_filtered[0]
        
#         for i in range(1, len(traj_state_time_filtered)):
#             if traj_state_value_filtered[i] != current_state:
#                 # State changed, save current region
#                 state_regions.append({
#                     'start': region_start,
#                     'end': traj_state_time_filtered[i],
#                     'state': current_state
#                 })
#                 # Start new region
#                 current_state = traj_state_value_filtered[i]
#                 region_start = traj_state_time_filtered[i]
        
#         # Add final region
#         state_regions.append({
#             'start': region_start,
#             'end': t_end_rel,
#             'state': current_state
#         })
    
#     for plot_idx, (ax, axis_idx) in enumerate(zip(axes, axis_indices)):
#         # Add background shading for trajectory states
#         added_labels = set()
#         for region in state_regions:
#             state = region['state']
#             if state in state_colors:
#                 color, label = state_colors[state]
#                 # Only add label once per state and only on first axis
#                 show_label = (plot_idx == 0 and label not in added_labels)
#                 ax.axvspan(region['start'], region['end'], alpha=0.4, color=color, 
#                           label=label if show_label else None)
#                 if show_label:
#                     added_labels.add(label)
        
#         # Plot controller reference
#         ax.plot(ctrl_time_filtered, ctrl_cart_ref_filtered[:, axis_idx], 'b-', linewidth=1, 
#                 label='Controller Reference', alpha=0.8)
        
#         # Plot controller feedback
#         ax.plot(ctrl_time_filtered, ctrl_cart_fb_filtered[:, axis_idx], 'g--', linewidth=1, 
#                 label='Controller Feedback', alpha=0.7)
        
#         # Plot trajectory chunks
#         for i, chunk_data in enumerate(chunks_cart):
#             ax.plot(chunk_data['time'], chunk_data['positions'][:, axis_idx], 'o--', 
#                     color=colors[i], label=f'Trajectory Chunk {i}', markersize=3, alpha=0.1)
        
#         # Add vertical line for gripper opening
#         if gripper_open_time is not None:
#             ax.axvline(x=gripper_open_time, color='red', linestyle='--', linewidth=2, 
#                       label='Gripper Opens' if plot_idx == 0 else None, alpha=0.7)
        
#         # Add vertical line for SLOW state start
#         if slow_state_time is not None:
#             ax.axvline(x=slow_state_time, color='orange', linestyle='--', linewidth=2, 
#                       label='SLOW State' if plot_idx == 0 else None, alpha=0.7)
        
#         # Add time delta annotation on first plot only
#         if plot_idx == 0 and time_delta is not None:
#             # Position annotation between the two vertical lines
#             mid_time = slow_state_time + 0.15
#             y_pos = ax.get_ylim()[1] * 0  # Near top of plot
            
#             ax.annotate(f'Δt = {time_delta*1000:.1f} ms', 
#                        xy=(mid_time, y_pos),
#                        xytext=(0, 0), textcoords='offset points',
#                        ha='center', va='top',
#                        bbox=dict(boxstyle='round,pad=0.5', facecolor='white', alpha=1),
#                        fontsize=11)
        
#         ax.set_xlim(t_start_rel, t_end_rel)
#         ax.set_ylabel(f'{coords[plot_idx]} Position (m)', fontsize=11)
#         ax.set_title(f'Cartesian {coords[plot_idx]} vs Time', fontsize=12)
#         ax.legend(loc='upper right', fontsize=9)
#         ax.grid(True, alpha=0.3, which='both')
#         ax.minorticks_on()
#         ax.grid(which='minor', alpha=0.15, linestyle=':')
    
#     axes[-1].set_xlabel('Time (s)', fontsize=12)
#     plt.suptitle('Trajectory Comparison in Cartesian Space', fontsize=14, y=1.00)
#     plt.tight_layout()
    
#     return fig


def convert_velocities_to_cartesian(positions_list, velocities_list, robot_utils):
    """
    Convert joint positions and velocities to Cartesian space velocities.
    Returns: cartesian_velocities (list of [vx, vy, vz, wx, wy, wz] velocities)
    """
    cartesian_velocities = []
    for q, qdot in zip(positions_list, velocities_list):
        vel_cart = robot_utils.forward_velocity(np.array(q), np.array(qdot))
        cartesian_velocities.append(vel_cart)
    return np.array(cartesian_velocities)

# def plot_velocity_comparison_cartesian(data_ctrl, data_ref_traj, robot_utils, data_debug, 
#                                        t_start_rel=None, t_end_rel=None, 
#                                        plot_angular=False, align_to_throw=True,
#                                        time_delta_throw=2.5):
#     """
#     Plot reference and feedback velocities in Cartesian space with debug signals and trajectory chunks.
    
#     Args:
#         data_ctrl: Controller state data (must contain velocities)
#         data_ref_traj: Reference trajectory chunks
#         robot_utils: Robot utilities for forward kinematics
#         data_debug: Debug signals (gripper and trajectory state)
#         t_start_rel: Start time relative to data start (seconds). If None, uses data minimum.
#         t_end_rel: End time relative to data start (seconds). If None, uses data maximum.
#         plot_angular: If True, plot angular velocities. If False, only plot linear velocities.
#         align_to_throw: If True, automatically align plot to THROW state.
#     """
#     # Convert controller data to Cartesian velocities
#     ctrl_vel_ref = convert_velocities_to_cartesian(
#         data_ctrl["reference_positions"], 
#         data_ctrl["reference_velocities"], 
#         robot_utils
#     )
#     ctrl_vel_fb = convert_velocities_to_cartesian(
#         data_ctrl["feedback_positions"], 
#         data_ctrl["feedback_velocities"], 
#         robot_utils
#     )
#     ctrl_time = np.array(data_ctrl["time"])
    
#     # Get time range
#     all_times = list(ctrl_time)
#     for chunk in data_ref_traj:
#         all_times.extend(chunk['time'])
#     all_times = np.array(all_times)
    
#     time_min = np.min(all_times)
#     time_max = np.max(all_times)
    
#     # Convert controller times to relative
#     ctrl_time_rel = ctrl_time - time_min
    
#     # Convert debug signal times to relative
#     gripper_time_rel = np.array(data_debug["gripper"]["time"]) - time_min
#     gripper_value = np.array(data_debug["gripper"]["value"])
    
#     traj_state_time_rel = np.array(data_debug["trajectory_state"]["time"]) - time_min
#     traj_state_value = np.array(data_debug["trajectory_state"]["value"])
    
#     # --- Automatic alignment to THROW state ---
#     if align_to_throw:
#         throw_indices = np.where(traj_state_value == 1)[0]
#         if len(throw_indices) > 0:
#             throw_start_rel = traj_state_time_rel[throw_indices[0]]
#             t_start_rel = max(0.0, throw_start_rel - 0.2)
#             t_end_rel = t_start_rel + time_delta_throw
#             print(f"[Velocity plot - Auto alignment] THROW starts at {throw_start_rel:.3f}s → "
#                   f"t_start_rel={t_start_rel:.3f}s, t_end_rel={t_end_rel:.3f}s")
#         else:
#             print("[Velocity plot - Auto alignment] No THROW state found — using default time range.")
    
#     if t_start_rel is None:
#         t_start_rel = 0.0
#     if t_end_rel is None:
#         t_end_rel = time_max - time_min
    
#     print(f"Velocity plot - Time window: {t_start_rel:.3f}s to {t_end_rel:.3f}s")
    
#     # Filter controller data by time window
#     t_start_abs = time_min + t_start_rel
#     t_end_abs = time_min + t_end_rel
    
#     mask_ctrl = (ctrl_time >= t_start_abs) & (ctrl_time <= t_end_abs)
#     ctrl_time_filtered = ctrl_time_rel[mask_ctrl]
#     ctrl_vel_ref_filtered = ctrl_vel_ref[mask_ctrl]
#     ctrl_vel_fb_filtered = ctrl_vel_fb[mask_ctrl]
    
#     print(f"Velocity plot - Controller points in window: {np.sum(mask_ctrl)}")
    
#     # Filter debug signals
#     mask_gripper = (gripper_time_rel >= t_start_rel) & (gripper_time_rel <= t_end_rel)
#     gripper_time_filtered = gripper_time_rel[mask_gripper]
#     gripper_value_filtered = gripper_value[mask_gripper]
    
#     mask_traj_state = (traj_state_time_rel >= t_start_rel) & (traj_state_time_rel <= t_end_rel)
#     traj_state_time_filtered = traj_state_time_rel[mask_traj_state]
#     traj_state_value_filtered = traj_state_value[mask_traj_state]
    
#     # Find gripper opening and SLOW state transitions
#     gripper_open_time = None
#     for i in range(1, len(gripper_value_filtered)):
#         if not gripper_value_filtered[i-1] and gripper_value_filtered[i]:
#             gripper_open_time = gripper_time_filtered[i]
#             break
    
#     slow_state_time = None
#     for i in range(1, len(traj_state_value_filtered)):
#         if traj_state_value_filtered[i] == 2 and traj_state_value_filtered[i-1] != 2:
#             slow_state_time = traj_state_time_filtered[i]
#             break
    
#     # Calculate time delta
#     time_delta = None
#     if gripper_open_time is not None and slow_state_time is not None:
#         time_delta = slow_state_time - gripper_open_time
    
#     # Convert trajectory chunks to Cartesian velocities and filter by relative time window
#     chunks_vel_cart = []
#     for chunk_idx, chunk in enumerate(data_ref_traj):
#         chunk_time = np.array(chunk['time'])
#         chunk_time_rel = chunk_time - time_min
#         mask_chunk = (chunk_time >= t_start_abs) & (chunk_time <= t_end_abs)
        
#         if np.any(mask_chunk):  # Only include chunks with data in the window
#             # Filter positions and velocities first, then convert to Cartesian
#             filtered_positions = [chunk["reference_positions"][i] for i in range(len(chunk["reference_positions"])) if mask_chunk[i]]
#             filtered_velocities = [chunk["reference_velocities"][i] for i in range(len(chunk["reference_velocities"])) if mask_chunk[i]]
#             chunk_vel_cart = convert_velocities_to_cartesian(filtered_positions, filtered_velocities, robot_utils)
#             chunks_vel_cart.append({
#                 'time': chunk_time_rel[mask_chunk],
#                 'velocities': chunk_vel_cart
#             })
#             print(f"Velocity trajectory chunk {chunk_idx}: {np.sum(mask_chunk)} points in window")
    
#     # Determine which velocity components to plot
#     if plot_angular:
#         coords = ['vX', 'vY', 'vZ', 'ωX', 'ωY', 'ωZ']
#         axis_indices = [0, 1, 2, 3, 4, 5]
#         ylabel_prefix = ['Linear', 'Linear', 'Linear', 'Angular', 'Angular', 'Angular']
#         ylabel_unit = ['(m/s)', '(m/s)', '(m/s)', '(rad/s)', '(rad/s)', '(rad/s)']
#         n_plots = 6
#     else:
#         coords = ['vX', 'vZ']
#         axis_indices = [0, 2]
#         ylabel_prefix = ['Linear', 'Linear']
#         ylabel_unit = ['(m/s)', '(m/s)']
#         n_plots = 2
    
#     # Create subplots
#     fig, axes = plt.subplots(n_plots, 1, figsize=(14, 4*n_plots))
#     if n_plots == 1:
#         axes = [axes]
    
#     # Define colors for trajectory states
#     state_colors = {
#         0: ('lightblue', 'IDLE'),
#         1: ('lightgreen', 'THROW'),
#         2: ('lightpink', 'SLOW'),
#         3: ('lightcoral', 'HOMING')
#     }
    
#     # Colors for trajectory chunks
#     colors = plt.cm.tab10(np.linspace(0, 1, len(chunks_vel_cart)))
    
#     # Build trajectory state regions
#     state_regions = []
#     if len(traj_state_time_filtered) > 0:
#         current_state = traj_state_value_filtered[0]
#         region_start = traj_state_time_filtered[0]
        
#         for i in range(1, len(traj_state_time_filtered)):
#             if traj_state_value_filtered[i] != current_state:
#                 state_regions.append({
#                     'start': region_start,
#                     'end': traj_state_time_filtered[i],
#                     'state': current_state
#                 })
#                 current_state = traj_state_value_filtered[i]
#                 region_start = traj_state_time_filtered[i]
        
#         state_regions.append({
#             'start': region_start,
#             'end': t_end_rel,
#             'state': current_state
#         })
    
#     # Plot each velocity component
#     for plot_idx, (ax, axis_idx) in enumerate(zip(axes, axis_indices)):
#         # Add background shading for trajectory states
#         added_labels = set()
#         for region in state_regions:
#             state = region['state']
#             if state in state_colors:
#                 color, label = state_colors[state]
#                 show_label = (plot_idx == 0 and label not in added_labels)
#                 ax.axvspan(region['start'], region['end'], alpha=0.4, color=color, 
#                           label=label if show_label else None)
#                 if show_label:
#                     added_labels.add(label)
        
#         # Plot reference velocity
#         ax.plot(ctrl_time_filtered, ctrl_vel_ref_filtered[:, axis_idx], 'b-', 
#                 linewidth=1, label='Reference Velocity', alpha=0.8)
        
#         # Plot feedback velocity
#         ax.plot(ctrl_time_filtered, ctrl_vel_fb_filtered[:, axis_idx], 'g--', 
#                 linewidth=1, label='Feedback Velocity', alpha=0.7)
        
#         # Plot trajectory chunk velocities
#         for i, chunk_data in enumerate(chunks_vel_cart):
#             ax.plot(chunk_data['time'], chunk_data['velocities'][:, axis_idx], 'o--', 
#                     color=colors[i], label=f'Trajectory Chunk {i}', markersize=3, alpha=0.6)
        
#         # Add vertical lines for events
#         if gripper_open_time is not None:
#             ax.axvline(x=gripper_open_time, color='red', linestyle='--', 
#                       linewidth=2, label='Gripper Opens' if plot_idx == 0 else None, alpha=0.7)
        
#         if slow_state_time is not None:
#             ax.axvline(x=slow_state_time, color='orange', linestyle='--', 
#                       linewidth=2, label='SLOW State' if plot_idx == 0 else None, alpha=0.7)
        
#         ax.set_xlim(t_start_rel, t_end_rel)
#         ax.set_ylabel(f'{ylabel_prefix[plot_idx]} {coords[plot_idx]} {ylabel_unit[plot_idx]}', 
#                      fontsize=11)
#         ax.set_title(f'Cartesian {coords[plot_idx]} vs Time', fontsize=12)
#         ax.legend(loc='upper right', fontsize=9)
#         ax.grid(True, alpha=0.3, which='both')
#         ax.minorticks_on()
#         ax.grid(which='minor', alpha=0.15, linestyle=':')
    
#     axes[-1].set_xlabel('Time (s)', fontsize=12)
#     plt.suptitle('Velocity Comparison in Cartesian Space', fontsize=14, y=1.00)
#     plt.tight_layout()
    
#     return fig

def plot_trajectory_comparison_cartesian(data_ctrl, data_ref_traj, robot_utils, data_debug, 
                                        joints_feedback_data,
                                        t_start_rel=None, t_end_rel=None, plot_y=False, align_to_throw=True, time_delta_throw=2.5):
    """
    Plot reference and feedback positions in Cartesian space with debug signals.
    Compares controller data and trajectory chunks. Uses joints_feedback_data for feedback positions.
    
    Args:
        data_ctrl: Controller state data
        data_ref_traj: Reference trajectory chunks
        robot_utils: Robot utilities for forward kinematics
        data_debug: Debug signals (gripper and trajectory state)
        joints_feedback_data: Joint feedback data (positions, velocities, efforts)
        t_start_rel: Start time relative to data start (seconds). If None, uses data minimum.
        t_end_rel: End time relative to data start (seconds). If None, uses data maximum.
        plot_y: If True, plot Y axis. If False, only plot X and Z.
        align_to_throw: If True, automatically align plot to THROW state.
    """
    # Convert controller reference data to Cartesian
    ctrl_cart_ref = convert_to_cartesian(data_ctrl["reference_positions"], robot_utils)
    ctrl_time = np.array(data_ctrl["time"])
    
    # Convert joints feedback data to Cartesian
    fb_cart = convert_to_cartesian(joints_feedback_data["feedback_joint_positions"], robot_utils)
    fb_time = np.array(joints_feedback_data["time"])
    
    # Get absolute time range from all sources
    all_times = list(ctrl_time) + list(fb_time)
    for chunk in data_ref_traj:
        all_times.extend(chunk['time'])
    all_times = np.array(all_times)
    
    time_min = np.min(all_times)
    time_max = np.max(all_times)
    
    # Convert times to relative
    ctrl_time_rel = ctrl_time - time_min
    fb_time_rel = fb_time - time_min
    
    # Convert debug signal times to relative
    gripper_time_rel = np.array(data_debug["gripper"]["time"]) - time_min
    gripper_value = np.array(data_debug["gripper"]["value"])
    
    traj_state_time_rel = np.array(data_debug["trajectory_state"]["time"]) - time_min
    traj_state_value = np.array(data_debug["trajectory_state"]["value"])
    
    # --- Automatic alignment to THROW state ---
    if align_to_throw:
        throw_indices = np.where(traj_state_value == 1)[0]
        if len(throw_indices) > 0:
            throw_start_rel = traj_state_time_rel[throw_indices[0]]
            t_start_rel = max(0.0, throw_start_rel - 0.2)
            t_end_rel = t_start_rel + time_delta_throw
            print(f"[Auto alignment] THROW starts at {throw_start_rel:.3f}s → "
                  f"t_start_rel={t_start_rel:.3f}s, t_end_rel={t_end_rel:.3f}s")
        else:
            print("[Auto alignment] No THROW state found — using default time range.")
    # ------------------------------------------------------
    
    if t_start_rel is None:
        t_start_rel = 0.0
    if t_end_rel is None:
        t_end_rel = time_max - time_min
    
    print(f"Plotting time window: {t_start_rel:.3f}s to {t_end_rel:.3f}s (duration: {t_end_rel - t_start_rel:.3f}s)")
    print(f"Full data relative time range: 0.000s to {time_max - time_min:.3f}s")
    
    # Filter controller reference data by relative time window
    t_start_abs = time_min + t_start_rel
    t_end_abs = time_min + t_end_rel
    
    mask_ctrl = (ctrl_time >= t_start_abs) & (ctrl_time <= t_end_abs)
    ctrl_time_filtered = ctrl_time_rel[mask_ctrl]
    ctrl_cart_ref_filtered = ctrl_cart_ref[mask_ctrl]
    
    # Filter feedback data by time window
    mask_fb = (fb_time >= t_start_abs) & (fb_time <= t_end_abs)
    fb_time_filtered = fb_time_rel[mask_fb]
    fb_cart_filtered = fb_cart[mask_fb]
    
    print(f"Controller reference points in window: {np.sum(mask_ctrl)}")
    print(f"Feedback points in window: {np.sum(mask_fb)}")
    
    # Filter debug signals by time window
    mask_gripper = (gripper_time_rel >= t_start_rel) & (gripper_time_rel <= t_end_rel)
    gripper_time_filtered = gripper_time_rel[mask_gripper]
    gripper_value_filtered = gripper_value[mask_gripper]
    
    mask_traj_state = (traj_state_time_rel >= t_start_rel) & (traj_state_time_rel <= t_end_rel)
    traj_state_time_filtered = traj_state_time_rel[mask_traj_state]
    traj_state_value_filtered = traj_state_value[mask_traj_state]
    
    # Find first gripper opening (false to true transition) in window
    gripper_open_time = None
    for i in range(1, len(gripper_value_filtered)):
        if not gripper_value_filtered[i-1] and gripper_value_filtered[i]:
            gripper_open_time = gripper_time_filtered[i]
            print(f"Gripper opens at t={gripper_open_time:.3f}s (relative)")
            break
    
    # Find first SLOW state (state 2) transition in window
    slow_state_time = None
    for i in range(1, len(traj_state_value_filtered)):
        if traj_state_value_filtered[i] == 2 and traj_state_value_filtered[i-1] != 2:
            slow_state_time = traj_state_time_filtered[i]
            print(f"SLOW state starts at t={slow_state_time:.3f}s (relative)")
            break
    
    # Calculate time delta
    time_delta = None
    if gripper_open_time is not None and slow_state_time is not None:
        time_delta = slow_state_time - gripper_open_time
        print(f"Time delta (SLOW - Gripper Open): {time_delta:.3f}s")
    
    # Convert trajectory chunks to Cartesian and filter by relative time window
    chunks_cart = []
    for chunk_idx, chunk in enumerate(data_ref_traj):
        chunk_time = np.array(chunk['time'])
        chunk_time_rel = chunk_time - time_min
        mask_chunk = (chunk_time >= t_start_abs) & (chunk_time <= t_end_abs)
        
        if np.any(mask_chunk):
            filtered_positions = [chunk["reference_positions"][i] for i in range(len(chunk["reference_positions"])) if mask_chunk[i]]
            chunk_cart = convert_to_cartesian(filtered_positions, robot_utils)
            chunks_cart.append({
                'time': chunk_time_rel[mask_chunk],
                'positions': chunk_cart
            })
            print(f"Trajectory chunk {chunk_idx}: {np.sum(mask_chunk)} points in window")
    
    # Determine which axes to plot
    if plot_y:
        coords = ['X', 'Y', 'Z']
        axis_indices = [0, 1, 2]
        n_plots = 3
    else:
        coords = ['X', 'Z']
        axis_indices = [0, 2]
        n_plots = 2
    
    # Create subplots
    fig, axes = plt.subplots(n_plots, 1, figsize=(14, 4*n_plots))
    if n_plots == 1:
        axes = [axes]
    
    # Define colors for trajectory states
    state_colors = {
        0: ('lightblue', 'IDLE'),
        1: ('lightgreen', 'THROW'),
        2: ('lightpink', 'SLOW'),
        3: ('lightcoral', 'HOMING')
    }
    
    colors = plt.cm.tab10(np.linspace(0, 1, len(chunks_cart)))
    
    # Build trajectory state regions
    state_regions = []
    if len(traj_state_time_filtered) > 0:
        current_state = traj_state_value_filtered[0]
        region_start = traj_state_time_filtered[0]
        
        for i in range(1, len(traj_state_time_filtered)):
            if traj_state_value_filtered[i] != current_state:
                state_regions.append({
                    'start': region_start,
                    'end': traj_state_time_filtered[i],
                    'state': current_state
                })
                current_state = traj_state_value_filtered[i]
                region_start = traj_state_time_filtered[i]
        
        state_regions.append({
            'start': region_start,
            'end': t_end_rel,
            'state': current_state
        })
    
    for plot_idx, (ax, axis_idx) in enumerate(zip(axes, axis_indices)):
        # Add background shading for trajectory states
        added_labels = set()
        for region in state_regions:
            state = region['state']
            if state in state_colors:
                color, label = state_colors[state]
                show_label = (plot_idx == 0 and label not in added_labels)
                ax.axvspan(region['start'], region['end'], alpha=0.4, color=color, 
                          label=label if show_label else None)
                if show_label:
                    added_labels.add(label)
        
        # Plot controller reference
        ax.plot(ctrl_time_filtered, ctrl_cart_ref_filtered[:, axis_idx], 'b-', linewidth=1, 
                label='Controller Reference', alpha=0.8)
        
        # Plot joints feedback (instead of controller feedback)
        ax.plot(fb_time_filtered, fb_cart_filtered[:, axis_idx], 'g--', linewidth=1, 
                label='Joint Feedback', alpha=0.7)
        
        # Plot trajectory chunks
        for i, chunk_data in enumerate(chunks_cart):
            ax.plot(chunk_data['time'], chunk_data['positions'][:, axis_idx], 'o--', 
                    color=colors[i], label=f'Trajectory Chunk {i}', markersize=3, alpha=0.1)
        
        # Add vertical line for gripper opening
        if gripper_open_time is not None:
            ax.axvline(x=gripper_open_time, color='red', linestyle='--', linewidth=2, 
                      label='Gripper Opens' if plot_idx == 0 else None, alpha=0.7)
        
        # Add vertical line for SLOW state start
        if slow_state_time is not None:
            ax.axvline(x=slow_state_time, color='orange', linestyle='--', linewidth=2, 
                      label='SLOW State' if plot_idx == 0 else None, alpha=0.7)
        
        # Add time delta annotation on first plot only
        if plot_idx == 0 and time_delta is not None:
            mid_time = slow_state_time + 0.15
            y_pos = ax.get_ylim()[1] * 0
            
            ax.annotate(f'Δt = {time_delta*1000:.1f} ms', 
                       xy=(mid_time, y_pos),
                       xytext=(0, 0), textcoords='offset points',
                       ha='center', va='top',
                       bbox=dict(boxstyle='round,pad=0.5', facecolor='white', alpha=1),
                       fontsize=11)
        
        ax.set_xlim(t_start_rel, t_end_rel)
        ax.set_ylabel(f'{coords[plot_idx]} Position (m)', fontsize=11)
        ax.set_title(f'Cartesian {coords[plot_idx]} vs Time', fontsize=12)
        ax.legend(loc='upper right', fontsize=9)
        ax.grid(True, alpha=0.3, which='both')
        ax.minorticks_on()
        ax.grid(which='minor', alpha=0.15, linestyle=':')
    
    axes[-1].set_xlabel('Time (s)', fontsize=12)
    plt.suptitle('Trajectory Comparison in Cartesian Space', fontsize=14, y=1.00)
    plt.tight_layout()
    
    return fig


def plot_velocity_comparison_cartesian(data_ctrl, data_ref_traj, robot_utils, data_debug, 
                                       joints_feedback_data,
                                       t_start_rel=None, t_end_rel=None, 
                                       plot_angular=False, align_to_throw=True,
                                       time_delta_throw=2.5):
    """
    Plot reference and feedback velocities in Cartesian space with debug signals and trajectory chunks.
    Uses joints_feedback_data for feedback velocities.
    
    Args:
        data_ctrl: Controller state data (must contain velocities)
        data_ref_traj: Reference trajectory chunks
        robot_utils: Robot utilities for forward kinematics
        data_debug: Debug signals (gripper and trajectory state)
        joints_feedback_data: Joint feedback data (positions, velocities, efforts)
        t_start_rel: Start time relative to data start (seconds). If None, uses data minimum.
        t_end_rel: End time relative to data start (seconds). If None, uses data maximum.
        plot_angular: If True, plot angular velocities. If False, only plot linear velocities.
        align_to_throw: If True, automatically align plot to THROW state.
    """
    # Convert controller reference data to Cartesian velocities
    ctrl_vel_ref = convert_velocities_to_cartesian(
        data_ctrl["reference_positions"], 
        data_ctrl["reference_velocities"], 
        robot_utils
    )
    ctrl_time = np.array(data_ctrl["time"])
    
    # Convert joints feedback data to Cartesian velocities
    fb_vel = convert_velocities_to_cartesian(
        joints_feedback_data["feedback_joint_positions"],
        joints_feedback_data["feedback_joint_velocities"],
        robot_utils
    )
    fb_time = np.array(joints_feedback_data["time"])
    
    # Get time range
    all_times = list(ctrl_time) + list(fb_time)
    for chunk in data_ref_traj:
        all_times.extend(chunk['time'])
    all_times = np.array(all_times)
    
    time_min = np.min(all_times)
    time_max = np.max(all_times)
    
    # Convert times to relative
    ctrl_time_rel = ctrl_time - time_min
    fb_time_rel = fb_time - time_min
    
    # Convert debug signal times to relative
    gripper_time_rel = np.array(data_debug["gripper"]["time"]) - time_min
    gripper_value = np.array(data_debug["gripper"]["value"])
    
    traj_state_time_rel = np.array(data_debug["trajectory_state"]["time"]) - time_min
    traj_state_value = np.array(data_debug["trajectory_state"]["value"])
    
    # --- Automatic alignment to THROW state ---
    if align_to_throw:
        throw_indices = np.where(traj_state_value == 1)[0]
        if len(throw_indices) > 0:
            throw_start_rel = traj_state_time_rel[throw_indices[0]]
            t_start_rel = max(0.0, throw_start_rel - 0.2)
            t_end_rel = t_start_rel + time_delta_throw
            print(f"[Velocity plot - Auto alignment] THROW starts at {throw_start_rel:.3f}s → "
                  f"t_start_rel={t_start_rel:.3f}s, t_end_rel={t_end_rel:.3f}s")
        else:
            print("[Velocity plot - Auto alignment] No THROW state found — using default time range.")
    
    if t_start_rel is None:
        t_start_rel = 0.0
    if t_end_rel is None:
        t_end_rel = time_max - time_min
    
    print(f"Velocity plot - Time window: {t_start_rel:.3f}s to {t_end_rel:.3f}s")
    
    # Filter controller data by time window
    t_start_abs = time_min + t_start_rel
    t_end_abs = time_min + t_end_rel
    
    mask_ctrl = (ctrl_time >= t_start_abs) & (ctrl_time <= t_end_abs)
    ctrl_time_filtered = ctrl_time_rel[mask_ctrl]
    ctrl_vel_ref_filtered = ctrl_vel_ref[mask_ctrl]
    
    # Filter feedback data by time window
    mask_fb = (fb_time >= t_start_abs) & (fb_time <= t_end_abs)
    fb_time_filtered = fb_time_rel[mask_fb]
    fb_vel_filtered = fb_vel[mask_fb]
    
    print(f"Velocity plot - Controller reference points in window: {np.sum(mask_ctrl)}")
    print(f"Velocity plot - Feedback points in window: {np.sum(mask_fb)}")
    
    # Filter debug signals
    mask_gripper = (gripper_time_rel >= t_start_rel) & (gripper_time_rel <= t_end_rel)
    gripper_time_filtered = gripper_time_rel[mask_gripper]
    gripper_value_filtered = gripper_value[mask_gripper]
    
    mask_traj_state = (traj_state_time_rel >= t_start_rel) & (traj_state_time_rel <= t_end_rel)
    traj_state_time_filtered = traj_state_time_rel[mask_traj_state]
    traj_state_value_filtered = traj_state_value[mask_traj_state]
    
    # Find gripper opening and SLOW state transitions
    gripper_open_time = None
    for i in range(1, len(gripper_value_filtered)):
        if not gripper_value_filtered[i-1] and gripper_value_filtered[i]:
            gripper_open_time = gripper_time_filtered[i]
            break
    
    slow_state_time = None
    for i in range(1, len(traj_state_value_filtered)):
        if traj_state_value_filtered[i] == 2 and traj_state_value_filtered[i-1] != 2:
            slow_state_time = traj_state_time_filtered[i]
            break
    
    # Calculate time delta
    time_delta = None
    if gripper_open_time is not None and slow_state_time is not None:
        time_delta = slow_state_time - gripper_open_time
    
    # Convert trajectory chunks to Cartesian velocities and filter by relative time window
    chunks_vel_cart = []
    for chunk_idx, chunk in enumerate(data_ref_traj):
        chunk_time = np.array(chunk['time'])
        chunk_time_rel = chunk_time - time_min
        mask_chunk = (chunk_time >= t_start_abs) & (chunk_time <= t_end_abs)
        
        if np.any(mask_chunk):
            filtered_positions = [chunk["reference_positions"][i] for i in range(len(chunk["reference_positions"])) if mask_chunk[i]]
            filtered_velocities = [chunk["reference_velocities"][i] for i in range(len(chunk["reference_velocities"])) if mask_chunk[i]]
            chunk_vel_cart = convert_velocities_to_cartesian(filtered_positions, filtered_velocities, robot_utils)
            chunks_vel_cart.append({
                'time': chunk_time_rel[mask_chunk],
                'velocities': chunk_vel_cart
            })
            print(f"Velocity trajectory chunk {chunk_idx}: {np.sum(mask_chunk)} points in window")
    
    # Determine which velocity components to plot
    if plot_angular:
        coords = ['vX', 'vY', 'vZ', 'ωX', 'ωY', 'ωZ']
        axis_indices = [0, 1, 2, 3, 4, 5]
        ylabel_prefix = ['Linear', 'Linear', 'Linear', 'Angular', 'Angular', 'Angular']
        ylabel_unit = ['(m/s)', '(m/s)', '(m/s)', '(rad/s)', '(rad/s)', '(rad/s)']
        n_plots = 6
    else:
        coords = ['vX', 'vZ']
        axis_indices = [0, 2]
        ylabel_prefix = ['Linear', 'Linear']
        ylabel_unit = ['(m/s)', '(m/s)']
        n_plots = 2
    
    # Create subplots
    fig, axes = plt.subplots(n_plots, 1, figsize=(14, 4*n_plots))
    if n_plots == 1:
        axes = [axes]
    
    # Define colors for trajectory states
    state_colors = {
        0: ('lightblue', 'IDLE'),
        1: ('lightgreen', 'THROW'),
        2: ('lightpink', 'SLOW'),
        3: ('lightcoral', 'HOMING')
    }
    
    # Colors for trajectory chunks
    colors = plt.cm.tab10(np.linspace(0, 1, len(chunks_vel_cart)))
    
    # Build trajectory state regions
    state_regions = []
    if len(traj_state_time_filtered) > 0:
        current_state = traj_state_value_filtered[0]
        region_start = traj_state_time_filtered[0]
        
        for i in range(1, len(traj_state_time_filtered)):
            if traj_state_value_filtered[i] != current_state:
                state_regions.append({
                    'start': region_start,
                    'end': traj_state_time_filtered[i],
                    'state': current_state
                })
                current_state = traj_state_value_filtered[i]
                region_start = traj_state_time_filtered[i]
        
        state_regions.append({
            'start': region_start,
            'end': t_end_rel,
            'state': current_state
        })
    
    # Plot each velocity component
    for plot_idx, (ax, axis_idx) in enumerate(zip(axes, axis_indices)):
        # Add background shading for trajectory states
        added_labels = set()
        for region in state_regions:
            state = region['state']
            if state in state_colors:
                color, label = state_colors[state]
                show_label = (plot_idx == 0 and label not in added_labels)
                ax.axvspan(region['start'], region['end'], alpha=0.4, color=color, 
                          label=label if show_label else None)
                if show_label:
                    added_labels.add(label)
        
        # Plot reference velocity
        ax.plot(ctrl_time_filtered, ctrl_vel_ref_filtered[:, axis_idx], 'b-', 
                linewidth=1, label='Reference Velocity', alpha=0.8)
        
        # Plot feedback velocity (from joints feedback)
        ax.plot(fb_time_filtered, fb_vel_filtered[:, axis_idx], 'g--', 
                linewidth=1, label='Joint Feedback Velocity', alpha=0.7)
        
        # Plot trajectory chunk velocities
        for i, chunk_data in enumerate(chunks_vel_cart):
            ax.plot(chunk_data['time'], chunk_data['velocities'][:, axis_idx], 'o--', 
                    color=colors[i], label=f'Trajectory Chunk {i}', markersize=3, alpha=0.6)
        
        # Add vertical lines for events
        if gripper_open_time is not None:
            ax.axvline(x=gripper_open_time, color='red', linestyle='--', 
                      linewidth=2, label='Gripper Opens' if plot_idx == 0 else None, alpha=0.7)
        
        if slow_state_time is not None:
            ax.axvline(x=slow_state_time, color='orange', linestyle='--', 
                      linewidth=2, label='SLOW State' if plot_idx == 0 else None, alpha=0.7)
        
        ax.set_xlim(t_start_rel, t_end_rel)
        ax.set_ylabel(f'{ylabel_prefix[plot_idx]} {coords[plot_idx]} {ylabel_unit[plot_idx]}', 
                     fontsize=11)
        ax.set_title(f'Cartesian {coords[plot_idx]} vs Time', fontsize=12)
        ax.legend(loc='upper right', fontsize=9)
        ax.grid(True, alpha=0.3, which='both')
        ax.minorticks_on()
        ax.grid(which='minor', alpha=0.15, linestyle=':')
    
    axes[-1].set_xlabel('Time (s)', fontsize=12)
    plt.suptitle('Velocity Comparison in Cartesian Space', fontsize=14, y=1.00)
    plt.tight_layout()
    
    return fig


def plot_acceleration_comparison_joint(data_ctrl, data_ref_traj, data_debug, 
                                       t_start_rel=None, t_end_rel=None, 
                                       align_to_throw=True, time_delta_throw=2.5):
    """
    Plot reference accelerations in joint space with debug signals and trajectory chunks.
    
    Args:
        data_ctrl: Controller state data (must contain reference_accelerations)
        data_ref_traj: Reference trajectory chunks
        data_debug: Debug signals (gripper and trajectory state)
        t_start_rel: Start time relative to data start (seconds). If None, uses data minimum.
        t_end_rel: End time relative to data start (seconds). If None, uses data maximum.
        align_to_throw: If True, automatically align plot to THROW state.
        time_delta_throw: Duration of time window for throw (default 2.5s)
    """
    # Get controller data
    ctrl_time = np.array(data_ctrl["time"])
    ctrl_acc_ref = np.array(data_ctrl["reference_accelerations"])
    
    # Get time range
    all_times = list(ctrl_time)
    for chunk in data_ref_traj:
        all_times.extend(chunk['time'])
    all_times = np.array(all_times)
    
    time_min = np.min(all_times)
    time_max = np.max(all_times)
    
    # Convert controller times to relative
    ctrl_time_rel = ctrl_time - time_min
    
    # Convert debug signal times to relative
    gripper_time_rel = np.array(data_debug["gripper"]["time"]) - time_min
    gripper_value = np.array(data_debug["gripper"]["value"])
    
    traj_state_time_rel = np.array(data_debug["trajectory_state"]["time"]) - time_min
    traj_state_value = np.array(data_debug["trajectory_state"]["value"])
    
    # --- Automatic alignment to THROW state ---
    if align_to_throw:
        throw_indices = np.where(traj_state_value == 1)[0]
        if len(throw_indices) > 0:
            throw_start_rel = traj_state_time_rel[throw_indices[0]]
            t_start_rel = max(0.0, throw_start_rel - 0.2)
            t_end_rel = t_start_rel + time_delta_throw
            print(f"[Acceleration plot - Auto alignment] THROW starts at {throw_start_rel:.3f}s → "
                  f"t_start_rel={t_start_rel:.3f}s, t_end_rel={t_end_rel:.3f}s")
        else:
            print("[Acceleration plot - Auto alignment] No THROW state found — using default time range.")
    
    if t_start_rel is None:
        t_start_rel = 0.0
    if t_end_rel is None:
        t_end_rel = time_max - time_min
    
    print(f"Acceleration plot - Time window: {t_start_rel:.3f}s to {t_end_rel:.3f}s")
    
    # Filter controller data by time window
    t_start_abs = time_min + t_start_rel
    t_end_abs = time_min + t_end_rel
    
    mask_ctrl = (ctrl_time >= t_start_abs) & (ctrl_time <= t_end_abs)
    ctrl_time_filtered = ctrl_time_rel[mask_ctrl]
    ctrl_acc_ref_filtered = ctrl_acc_ref[mask_ctrl]
    
    print(f"Acceleration plot - Controller points in window: {np.sum(mask_ctrl)}")
    
    # Filter debug signals
    mask_gripper = (gripper_time_rel >= t_start_rel) & (gripper_time_rel <= t_end_rel)
    gripper_time_filtered = gripper_time_rel[mask_gripper]
    gripper_value_filtered = gripper_value[mask_gripper]
    
    mask_traj_state = (traj_state_time_rel >= t_start_rel) & (traj_state_time_rel <= t_end_rel)
    traj_state_time_filtered = traj_state_time_rel[mask_traj_state]
    traj_state_value_filtered = traj_state_value[mask_traj_state]
    
    # Find gripper opening and SLOW state transitions
    gripper_open_time = None
    for i in range(1, len(gripper_value_filtered)):
        if not gripper_value_filtered[i-1] and gripper_value_filtered[i]:
            gripper_open_time = gripper_time_filtered[i]
            break
    
    slow_state_time = None
    for i in range(1, len(traj_state_value_filtered)):
        if traj_state_value_filtered[i] == 2 and traj_state_value_filtered[i-1] != 2:
            slow_state_time = traj_state_time_filtered[i]
            break
    
    # Calculate time delta
    time_delta = None
    if gripper_open_time is not None and slow_state_time is not None:
        time_delta = slow_state_time - gripper_open_time
    
    # Filter trajectory chunks by time window
    chunks_acc = []
    for chunk_idx, chunk in enumerate(data_ref_traj):
        chunk_time = np.array(chunk['time'])
        chunk_time_rel = chunk_time - time_min
        mask_chunk = (chunk_time >= t_start_abs) & (chunk_time <= t_end_abs)
        
        if np.any(mask_chunk):  # Only include chunks with data in the window
            filtered_accelerations = [chunk["reference_accelerations"][i] 
                                     for i in range(len(chunk["reference_accelerations"])) 
                                     if mask_chunk[i]]
            chunks_acc.append({
                'time': chunk_time_rel[mask_chunk],
                'accelerations': np.array(filtered_accelerations)
            })
            print(f"Acceleration trajectory chunk {chunk_idx}: {np.sum(mask_chunk)} points in window")
    
    # Joint names
    joint_names = ['Joint 1', 'Joint 2', 'Joint 3', 'Joint 4', 'Joint 5', 'Joint 6']
    n_joints = 6
    
    # Create subplots
    fig, axes = plt.subplots(n_joints, 1, figsize=(14, 3*n_joints))
    
    # Define colors for trajectory states
    state_colors = {
        0: ('lightblue', 'IDLE'),
        1: ('lightgreen', 'THROW'),
        2: ('lightpink', 'SLOW'),
        3: ('lightcoral', 'HOMING')
    }
    
    # Colors for trajectory chunks
    colors = plt.cm.tab10(np.linspace(0, 1, len(chunks_acc)))
    
    # Build trajectory state regions
    state_regions = []
    if len(traj_state_time_filtered) > 0:
        current_state = traj_state_value_filtered[0]
        region_start = traj_state_time_filtered[0]
        
        for i in range(1, len(traj_state_time_filtered)):
            if traj_state_value_filtered[i] != current_state:
                state_regions.append({
                    'start': region_start,
                    'end': traj_state_time_filtered[i],
                    'state': current_state
                })
                current_state = traj_state_value_filtered[i]
                region_start = traj_state_time_filtered[i]
        
        state_regions.append({
            'start': region_start,
            'end': t_end_rel,
            'state': current_state
        })
    
    # Plot each joint
    for joint_idx in range(n_joints):
        ax = axes[joint_idx]
        
        # Add background shading for trajectory states
        added_labels = set()
        for region in state_regions:
            state = region['state']
            if state in state_colors:
                color, label = state_colors[state]
                show_label = (joint_idx == 0 and label not in added_labels)
                ax.axvspan(region['start'], region['end'], alpha=0.4, color=color, 
                          label=label if show_label else None)
                if show_label:
                    added_labels.add(label)
        
        # Plot controller reference acceleration
        ax.plot(ctrl_time_filtered, ctrl_acc_ref_filtered[:, joint_idx], 'b-', 
                linewidth=1, label='Reference Acceleration', alpha=0.8)
        
        # Plot trajectory chunk accelerations
        for i, chunk_data in enumerate(chunks_acc):
            ax.plot(chunk_data['time'], chunk_data['accelerations'][:, joint_idx], 'o--', 
                    color=colors[i], label=f'Trajectory Chunk {i}', markersize=3, alpha=0.6)
        
        # Add vertical lines for events
        if gripper_open_time is not None:
            ax.axvline(x=gripper_open_time, color='red', linestyle='--', 
                      linewidth=2, label='Gripper Opens' if joint_idx == 0 else None, alpha=0.7)
        
        if slow_state_time is not None:
            ax.axvline(x=slow_state_time, color='orange', linestyle='--', 
                      linewidth=2, label='SLOW State' if joint_idx == 0 else None, alpha=0.7)
        
        # Add time delta annotation on first plot only
        if joint_idx == 0 and time_delta is not None:
            mid_time = slow_state_time + 0.15
            y_pos = ax.get_ylim()[1] * 0.9
            
            ax.annotate(f'Δt = {time_delta*1000:.1f} ms', 
                       xy=(mid_time, y_pos),
                       xytext=(0, 0), textcoords='offset points',
                       ha='center', va='top',
                       bbox=dict(boxstyle='round,pad=0.5', facecolor='white', alpha=1),
                       fontsize=11)
        
        ax.set_xlim(t_start_rel, t_end_rel)
        ax.set_ylabel(f'{joint_names[joint_idx]}\nAccel (rad/s²)', fontsize=10)
        ax.set_title(f'{joint_names[joint_idx]} Acceleration vs Time', fontsize=11)
        ax.legend(loc='upper right', fontsize=8)
        ax.grid(True, alpha=0.3, which='both')
        ax.minorticks_on()
        ax.grid(which='minor', alpha=0.15, linestyle=':')
    
    axes[-1].set_xlabel('Time (s)', fontsize=12)
    plt.suptitle('Joint Acceleration Comparison', fontsize=14, y=1.00)
    plt.tight_layout()
    
    return fig


def plot_end_effector_angular_velocity(data_ctrl, data_ref_traj, robot_utils, data_debug, 
                                       joints_feedback_data,
                                       t_start_rel=None, t_end_rel=None, 
                                       align_to_throw=True, time_delta_throw=2.5):
    """
    Plot reference and feedback angular velocities at the end effector with debug signals and trajectory states.
    
    Args:
        data_ctrl: Controller state data (must contain velocities)
        data_ref_traj: Reference trajectory chunks
        robot_utils: Robot utilities for forward kinematics
        data_debug: Debug signals (gripper and trajectory state)
        joints_feedback_data: Joint feedback data (positions, velocities, efforts)
        t_start_rel: Start time relative to data start (seconds). If None, uses data minimum.
        t_end_rel: End time relative to data start (seconds). If None, uses data maximum.
        align_to_throw: If True, automatically align plot to THROW state.
        time_delta_throw: Duration of time window for throw (default 2.5s)
    """
    # Convert controller reference data to Cartesian velocities
    ctrl_vel_ref = convert_velocities_to_cartesian(
        data_ctrl["reference_positions"], 
        data_ctrl["reference_velocities"], 
        robot_utils
    )
    ctrl_time = np.array(data_ctrl["time"])
    
    # Convert joints feedback data to Cartesian velocities
    fb_vel = convert_velocities_to_cartesian(
        joints_feedback_data["feedback_joint_positions"],
        joints_feedback_data["feedback_joint_velocities"],
        robot_utils
    )
    fb_time = np.array(joints_feedback_data["time"])
    
    # Get time range
    all_times = list(ctrl_time) + list(fb_time)
    for chunk in data_ref_traj:
        all_times.extend(chunk['time'])
    all_times = np.array(all_times)
    
    time_min = np.min(all_times)
    time_max = np.max(all_times)
    
    # Convert times to relative
    ctrl_time_rel = ctrl_time - time_min
    fb_time_rel = fb_time - time_min
    
    # Convert debug signal times to relative
    gripper_time_rel = np.array(data_debug["gripper"]["time"]) - time_min
    gripper_value = np.array(data_debug["gripper"]["value"])
    
    traj_state_time_rel = np.array(data_debug["trajectory_state"]["time"]) - time_min
    traj_state_value = np.array(data_debug["trajectory_state"]["value"])
    
    # --- Automatic alignment to THROW state ---
    if align_to_throw:
        throw_indices = np.where(traj_state_value == 1)[0]
        if len(throw_indices) > 0:
            throw_start_rel = traj_state_time_rel[throw_indices[0]]
            t_start_rel = max(0.0, throw_start_rel - 0.2)
            t_end_rel = t_start_rel + time_delta_throw
            print(f"[Angular velocity plot - Auto alignment] THROW starts at {throw_start_rel:.3f}s → "
                  f"t_start_rel={t_start_rel:.3f}s, t_end_rel={t_end_rel:.3f}s")
        else:
            print("[Angular velocity plot - Auto alignment] No THROW state found — using default time range.")
    
    if t_start_rel is None:
        t_start_rel = 0.0
    if t_end_rel is None:
        t_end_rel = time_max - time_min
    
    print(f"Angular velocity plot - Time window: {t_start_rel:.3f}s to {t_end_rel:.3f}s")
    
    # Filter controller data by time window
    t_start_abs = time_min + t_start_rel
    t_end_abs = time_min + t_end_rel
    
    mask_ctrl = (ctrl_time >= t_start_abs) & (ctrl_time <= t_end_abs)
    ctrl_time_filtered = ctrl_time_rel[mask_ctrl]
    ctrl_vel_ref_filtered = ctrl_vel_ref[mask_ctrl]
    
    # Filter feedback data by time window
    mask_fb = (fb_time >= t_start_abs) & (fb_time <= t_end_abs)
    fb_time_filtered = fb_time_rel[mask_fb]
    fb_vel_filtered = fb_vel[mask_fb]
    
    print(f"Angular velocity plot - Controller reference points in window: {np.sum(mask_ctrl)}")
    print(f"Angular velocity plot - Feedback points in window: {np.sum(mask_fb)}")
    
    # Filter debug signals
    mask_gripper = (gripper_time_rel >= t_start_rel) & (gripper_time_rel <= t_end_rel)
    gripper_time_filtered = gripper_time_rel[mask_gripper]
    gripper_value_filtered = gripper_value[mask_gripper]
    
    mask_traj_state = (traj_state_time_rel >= t_start_rel) & (traj_state_time_rel <= t_end_rel)
    traj_state_time_filtered = traj_state_time_rel[mask_traj_state]
    traj_state_value_filtered = traj_state_value[mask_traj_state]
    
    # Find gripper opening and SLOW state transitions
    gripper_open_time = None
    for i in range(1, len(gripper_value_filtered)):
        if not gripper_value_filtered[i-1] and gripper_value_filtered[i]:
            gripper_open_time = gripper_time_filtered[i]
            print(f"Gripper opens at t={gripper_open_time:.3f}s (relative)")
            break
    
    slow_state_time = None
    for i in range(1, len(traj_state_value_filtered)):
        if traj_state_value_filtered[i] == 2 and traj_state_value_filtered[i-1] != 2:
            slow_state_time = traj_state_time_filtered[i]
            print(f"SLOW state starts at t={slow_state_time:.3f}s (relative)")
            break
    
    # Calculate time delta
    time_delta = None
    if gripper_open_time is not None and slow_state_time is not None:
        time_delta = slow_state_time - gripper_open_time
        print(f"Time delta (SLOW - Gripper Open): {time_delta:.3f}s")
    
    # Convert trajectory chunks to Cartesian velocities and filter by relative time window
    chunks_vel_cart = []
    for chunk_idx, chunk in enumerate(data_ref_traj):
        chunk_time = np.array(chunk['time'])
        chunk_time_rel = chunk_time - time_min
        mask_chunk = (chunk_time >= t_start_abs) & (chunk_time <= t_end_abs)
        
        if np.any(mask_chunk):
            filtered_positions = [chunk["reference_positions"][i] for i in range(len(chunk["reference_positions"])) if mask_chunk[i]]
            filtered_velocities = [chunk["reference_velocities"][i] for i in range(len(chunk["reference_velocities"])) if mask_chunk[i]]
            chunk_vel_cart = convert_velocities_to_cartesian(filtered_positions, filtered_velocities, robot_utils)
            chunks_vel_cart.append({
                'time': chunk_time_rel[mask_chunk],
                'velocities': chunk_vel_cart
            })
            print(f"Angular velocity trajectory chunk {chunk_idx}: {np.sum(mask_chunk)} points in window")
    
    # Angular velocity component (index 4 for ωY)
    coords = ['ωY']
    axis_indices = [4]
    n_plots = 1
    
    # Create subplots
    fig, axes = plt.subplots(n_plots, 1, figsize=(14, 5))
    axes = [axes]  # Make it iterable
    
    # Define colors for trajectory states
    state_colors = {
        0: ('lightblue', 'IDLE'),
        1: ('lightgreen', 'THROW'),
        2: ('lightpink', 'SLOW'),
        3: ('lightcoral', 'HOMING')
    }
    
    # Colors for trajectory chunks
    colors = plt.cm.tab10(np.linspace(0, 1, len(chunks_vel_cart)))
    
    # Build trajectory state regions
    state_regions = []
    if len(traj_state_time_filtered) > 0:
        current_state = traj_state_value_filtered[0]
        region_start = traj_state_time_filtered[0]
        
        for i in range(1, len(traj_state_time_filtered)):
            if traj_state_value_filtered[i] != current_state:
                state_regions.append({
                    'start': region_start,
                    'end': traj_state_time_filtered[i],
                    'state': current_state
                })
                current_state = traj_state_value_filtered[i]
                region_start = traj_state_time_filtered[i]
        
        state_regions.append({
            'start': region_start,
            'end': t_end_rel,
            'state': current_state
        })
    
    # Plot each angular velocity component
    for plot_idx, (ax, axis_idx) in enumerate(zip(axes, axis_indices)):
        # Add background shading for trajectory states
        added_labels = set()
        for region in state_regions:
            state = region['state']
            if state in state_colors:
                color, label = state_colors[state]
                show_label = (plot_idx == 0 and label not in added_labels)
                ax.axvspan(region['start'], region['end'], alpha=0.4, color=color, 
                          label=label if show_label else None)
                if show_label:
                    added_labels.add(label)
        
        # Plot reference angular velocity (convert rad/s to deg/s)
        ax.plot(ctrl_time_filtered, np.rad2deg(ctrl_vel_ref_filtered[:, axis_idx]), 'b-', 
                linewidth=1.5, label='Reference Angular Velocity', alpha=0.8)
        
        # Plot feedback angular velocity (convert rad/s to deg/s)
        ax.plot(fb_time_filtered, np.rad2deg(fb_vel_filtered[:, axis_idx]), 'g--', 
                linewidth=1.5, label='Joint Feedback Angular Velocity', alpha=0.7)
        
        # Plot trajectory chunk angular velocities (convert rad/s to deg/s)
        for i, chunk_data in enumerate(chunks_vel_cart):
            ax.plot(chunk_data['time'], np.rad2deg(chunk_data['velocities'][:, axis_idx]), 'o--', 
                    color=colors[i], label=f'Trajectory Chunk {i}', markersize=3, alpha=0.6)
        
        # Add vertical line for gripper opening
        if gripper_open_time is not None:
            ax.axvline(x=gripper_open_time, color='red', linestyle='--', 
                      linewidth=2, label='Gripper Opens' if plot_idx == 0 else None, alpha=0.7)
        
        # Add vertical line for SLOW state start
        if slow_state_time is not None:
            ax.axvline(x=slow_state_time, color='orange', linestyle='--', 
                      linewidth=2, label='SLOW State' if plot_idx == 0 else None, alpha=0.7)
        
        # # Add time delta annotation on first plot only
        # if plot_idx == 0 and time_delta is not None:
        #     mid_time = slow_state_time + 0.15
        #     y_min, y_max = ax.get_ylim()
        #     y_pos = y_max * 0.9
            
        #     ax.annotate(f'Δt = {time_delta*1000:.1f} ms', 
        #                xy=(mid_time, y_pos),
        #                xytext=(0, 0), textcoords='offset points',
        #                ha='center', va='top',
        #                bbox=dict(boxstyle='round,pad=0.5', facecolor='white', alpha=1),
        #                fontsize=11)
        
        ax.set_xlim(t_start_rel, t_end_rel)
        ax.set_ylabel(f'Angular Velocity {coords[plot_idx]}\n(deg/s)', fontsize=11)
        ax.set_title(f'End Effector Angular Velocity {coords[plot_idx]} vs Time', fontsize=12)
        ax.legend(loc='upper right', fontsize=9)
        ax.grid(True, alpha=0.3, which='both')
        ax.minorticks_on()
        ax.grid(which='minor', alpha=0.15, linestyle=':')
    
    axes[-1].set_xlabel('Time (s)', fontsize=12)
    plt.suptitle('End Effector Angular Velocity Comparison', fontsize=14, y=1.00)
    plt.tight_layout()
    
    return fig


if __name__ == "__main__":
    bag_folder = os.path.join(os.path.dirname(__file__), "../") + 'analysis/log_251105_0.12_com_18_throws/Robot_Throwing_Experiments'

    db3_bags = []
    
    for root, dirs, files in os.walk(bag_folder):
        for file in files:
            if file.endswith('.db3'):
                db3_bags.append(os.path.join(root, file))
    
    count = len(db3_bags)
    print(f"Found {count} ROS2 bags (.db3 files)")
    print(db3_bags)
    
    # bag_path = "/home/ros/ros2_ws/src/throw_flip_demo/analysis/log_251106_190940_0.12_com_18_throws/Robot_Throwing_Experiments/COM_1_pitch_02_speed_085_damping_02/T1/log/log_0.db3"
    bag_path = "/home/ros/ros2_ws/src/throw_flip_demo/analysis/log_251111_085434_0.12_com_18_throws_test_COLD/Robot_Throwing_Experiments/COM_1_pitch_02_speed_085_damping_02/T1/log/log_0.db3"
    assert(bag_path)
    # data_ctrl = get_reference_and_feedback_controller(bag_path)
    # data_ref_traj = get_reference_traj(bag_path)
    # data_debug = get_debug_signals(bag_path)
    
    data = extract_bag_data(bag_path)

    # Access the data
    controller_data = data["controller_state"]
    joints_feedback_data = data["joints_feedback"]
    trajectory_chunks = data["trajectory_chunks"]
    debug_signals = data["debug_signals"]
    
    robot_utils = RobotUtils()
    fig_pos = plot_trajectory_comparison_cartesian(
        controller_data, trajectory_chunks, robot_utils, debug_signals, joints_feedback_data,
        t_start_rel=32.8, t_end_rel=35, align_to_throw=True)
    fig_vel = plot_velocity_comparison_cartesian(
        controller_data, trajectory_chunks, robot_utils, debug_signals, joints_feedback_data,
        t_start_rel=32.8, t_end_rel=35, plot_angular=False, align_to_throw=True
    )
    fig_acc = plot_acceleration_comparison_joint(
        controller_data, trajectory_chunks, debug_signals,
        t_start_rel=32.8, t_end_rel=35, align_to_throw=True
    )
    fig_angvel = plot_end_effector_angular_velocity(
        controller_data, trajectory_chunks, robot_utils, debug_signals, 
        joints_feedback_data,t_start_rel=None, t_end_rel=None, align_to_throw=True,
        time_delta_throw=2.5)
    plt.show()
