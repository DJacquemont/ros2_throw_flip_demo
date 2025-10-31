import numpy as np
from scipy.spatial.transform import Rotation as R

def compute_correct_angle(quat, vect = np.array((1, 0, 0))):
    #### angle estimation ###
    rots = R.from_quat(quat.T)
    vect_rot = rots.as_matrix() @ vect

    # We only care about plan X-Z
    vect_rot_phi = vect_rot[[0, 2]] if vect_rot.ndim == 1 else vect_rot[:, [0, 2]]
    vect_zero = np.array((0, -1))
    phi = angle_between(vect_zero, vect_rot_phi)

    return phi


def angle_between(v1, v2):
    """
    Compute the signed angle (in degrees) between vector v1 and vector(s) v2.
    v1: A 1D numpy array (single vector).
    v2: A 1D numpy array (single vector) or a 2D numpy array (list of vectors).
    Returns: The signed angle(s) in degrees.
    """
    v1 = np.asarray(v1)
    v2 = np.asarray(v2)

    # Compute the dot product
    dot_product = np.dot(v1, v2) if v2.ndim == 1 else np.dot(v1, v2.T)
    
    # Compute the norms
    norm_v1 = np.linalg.norm(v1)
    norm_v2 = np.linalg.norm(v2, axis=1) if v2.ndim == 2 else np.linalg.norm(v2)

    # Cosine of the angle
    cos_theta = dot_product / (norm_v1 * norm_v2)

    # Clip values to avoid numerical issues (e.g., cos_theta slightly > 1 due to floating-point errors)
    cos_theta = np.clip(cos_theta, -1.0, 1.0)

    # Compute the angle in radians
    angle_rad = np.arccos(cos_theta)

    # Compute the sign of the angle using the cross product
    if v2.ndim == 1:
        cross_product = np.cross(v1, v2)
        sign = np.sign(cross_product)
        signed_angle_rad = angle_rad * sign
        return np.degrees(signed_angle_rad)
    else:
        cross_product = np.cross(v1, v2)  # Cross product for each vector
        sign = np.sign(cross_product[:])  # Take the z-component of the cross product
        signed_angle_rad = angle_rad * sign
        return np.degrees(signed_angle_rad)


def compute_object_position(positions, orientations, com):
    vector_com = np.array(com)
    #vector_com = np.array((0, 0, -com))
    vector_com_oriented = orientations @ vector_com
    new_positions = positions +  orientations @ vector_com
    #print(np.mean(vector_com_oriented[:50],axis=0))

    return new_positions

def is_objective_reached(obj_pose, table_z, obj_lenght, com_offset):
    quat = np.array([obj_pose.orientation.x, obj_pose.orientation.y, obj_pose.orientation.z, obj_pose.orientation.w])
    pos = np.array([obj_pose.position.x, obj_pose.position.y, obj_pose.position.z])
    rots = R.from_quat(quat)

    # This represents the shift between the motive origin (tip) and the other tip of the object
    proj = np.array([obj_lenght-com_offset, 0, 0])
    proj_vect1 = rots.as_matrix() @ proj

    proj2 = np.array([-com_offset, 0, 0])
    proj_vect2 = rots.as_matrix() @ proj2

    # Each represent a tip of the bar
    # pos_z_com1 is the tip of the bar where the frame origin of motive is located
    # pos_z_com2 is the other tip
    pos_z_com1 = pos + proj_vect1
    pos_z_com2 = pos + proj_vect2

    pos_z_lower = min(pos_z_com1[2], pos_z_com2[2])

    phi = compute_correct_angle(quat)
    return pos_z_lower < table_z, phi


def landing_state(traj_x, traj_z, traj_theta, traj_t, target_height, time_slowing):
        # Getting initial and final state
        idx_below = np.intersect1d(np.where(traj_z < target_height), np.where(traj_t > time_slowing)[0])
        idx1 = [idx_below[0]-1]  # Last index above target height
        idx2 = idx_below[0]   # First index above target height

        delta_z = traj_z[idx1] - traj_z[idx2]
        delta_x = traj_x[idx1] - traj_x[idx2]
        delta_angle = traj_theta[idx1] - traj_theta[idx2]
        delta_t = traj_t[idx1] - traj_t[idx2]

        # Interpolate the x and angle at the target height using linear interpolation w.r.t. time
        x_land = (traj_x[idx1] - delta_x * (traj_z[idx1] - target_height) / delta_z).item()
        theta_land = (traj_theta[idx1] - delta_angle * (traj_z[idx1] - target_height) / delta_z).item()
        t_land = (traj_t[idx1] - delta_t * (traj_z[idx1] - target_height) / delta_z).item()

        return x_land, theta_land, t_land


def compute_object_trajectory(q_o, v_o, time_estimation, t_land):
    max_time = t_land - time_estimation + 1/240 # Added one time step to be sure to pass 0 target height
    time_steps = np.linspace(0, max_time, 100)  # Generate time array

    g = -9.81  # Gravitational acceleration (m/s^2)

    # Initialize trajectories
    t_o_trajectory = np.zeros((len(time_steps)))
    q_o_trajectory = np.zeros((len(time_steps), 3))
    v_o_trajectory = np.zeros((len(time_steps), 3))


    # Set initial conditions
    q_o_trajectory[0, :] = q_o
    v_o_trajectory[0, :] = v_o
    t_o_trajectory[0] = time_estimation

    # Propagate with gravity for the z component
    for i in range(1, len(time_steps)):
        t_o_trajectory[i] = time_estimation + time_steps[i]
        t = time_steps[i]

        # Update velocities
        v_o_trajectory[i, 0] = v_o_trajectory[0, 0]  # Constant velocity in x
        v_o_trajectory[i, 1] = v_o_trajectory[0, 1] + g * t  # Gravity affects z
        v_o_trajectory[i, 2] = v_o_trajectory[0, 2]  # Constant angular velocity (theta)

        # Update positions
        q_o_trajectory[i, 0] = q_o_trajectory[0, 0] + v_o_trajectory[0, 0] * t  # X position
        q_o_trajectory[i, 1] = q_o_trajectory[0, 1] + v_o_trajectory[0, 1] * t + 0.5 * g * t**2  # Z position
        q_o_trajectory[i, 2] = q_o_trajectory[0, 2] + v_o_trajectory[0, 2] * t  # Theta position

     


    return q_o_trajectory, v_o_trajectory, t_o_trajectory