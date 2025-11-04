import os
import time
import sys
import numpy as np
import pandas as pd
import copy
from scipy import interpolate
from scipy.spatial.transform import Rotation as R
from scipy.signal import savgol_filter

import matplotlib.pyplot as plt
from throw_flip_demo.robot_utils import RobotUtils
from throw_flip_demo.utils import compute_correct_angle, compute_object_position, landing_state, compute_object_trajectory

from throw_flip_demo.models import Models, _compute_landing_state, model_subset



prediction_height = 0.10 #Set to None to take value at the target height
target_height = 0.00 
order = 3
window = 31

# Helper function to extract parameters from file name
def extract_params(file_name):
    # Split the filename to get the parameters
    parts = file_name.replace('.csv', '').split('_')
    pitch = float(parts[1] + '.' + parts[2])
    speed = float(parts[4] + '.' + parts[5])
    damping = float(parts[7] + '.' + parts[8])
    return pitch, speed, damping

def extract_parameters(data, data_parameters, com_offset, plot=False, prediction_height = None):
    # TODO: Verify the sign of extracted angles (both optitrack and ee FK)
    

    data = data
    data_parameters = data_parameters
    robot_utils = RobotUtils()
    rows = []
    optimal_time_after = 0.050 # 20ms

    print("Extracting parameters")

    # Handles model_plot with lots of data or iterative with only one new data
    if isinstance(data_parameters[0], tuple):
        len_data = len(data)
    elif isinstance(data_parameters[0], float):
        len_data = 1

    for data_index in range(len_data):
        if len_data == 1:
            pitch, speed, damping = data_parameters
            data_throw = data
        else:
            pitch, speed, damping = data_parameters[data_index]
            data_throw = data[data_index]
        time_slowing = data_throw['time_slowing']
        optitrack_position = data_throw['bar_positions']
        optitrack_orientation = data_throw['bar_quaternions']
        optitrack_t = data_throw['bar_state_time']
        print(optitrack_position)
        optitrack_x = optitrack_position[0,:]
        optitrack_y = optitrack_position[1,:]
        optitrack_z = optitrack_position[2,:]
        optitrack_qx = optitrack_orientation[0,:]
        optitrack_qy = optitrack_orientation[1,:]
        optitrack_qz = optitrack_orientation[2,:]
        optitrack_qw = optitrack_orientation[3,:]

        proj = np.array([com_offset, 0, 0])
        quat = np.array([optitrack_qx, optitrack_qy, optitrack_qz, optitrack_qw]).T
        rotation = R.from_quat(quat)
        proj_vect = rotation.apply(proj) 
        optitrack_x += proj_vect[:,0]
        optitrack_y += proj_vect[:,1]
        optitrack_z += proj_vect[:,2]


        
        optitrack_theta = compute_correct_angle(np.array([optitrack_qx, optitrack_qy, optitrack_qz, optitrack_qw]))
        optitrack_theta = np.array(optitrack_theta).squeeze()
        optitrack_theta = np.unwrap(optitrack_theta*np.pi/180)*180/np.pi

        # Values and derivatives
        optitrack_t_old = optitrack_t
        optitrack_t = np.linspace(optitrack_t[0], optitrack_t[-1], optitrack_t.shape[0]) 
        optitrack_x = interpolate.interp1d(optitrack_t_old, optitrack_x, kind='linear')(optitrack_t)
        optitrack_z = interpolate.interp1d(optitrack_t_old, optitrack_z, kind='linear')(optitrack_t)
        optitrack_theta = interpolate.interp1d(optitrack_t_old, optitrack_theta, kind='linear')(optitrack_t)
        optitrack_vx = savgol_filter(optitrack_x, window_length=window, polyorder=order, deriv=1, delta=np.mean(np.diff(optitrack_t)))
        optitrack_vz = savgol_filter(optitrack_z, window_length=window, polyorder=order, deriv=1, delta=np.mean(np.diff(optitrack_t)))
        optitrack_omega = savgol_filter(optitrack_theta, window_length=window, polyorder=order, deriv=1, delta=np.mean(np.diff(optitrack_t)))


        # Interpolate the x and angle at the target height using linear interpolation w.r.t. time
        x_land, theta_land, t_land = landing_state(optitrack_x, optitrack_z, optitrack_theta, optitrack_t, target_height, time_slowing)

        robot_state = data_throw['robot_state'][:,0,:]
        ee_t = data_throw['robot_state_time']
        ee_x, ee_y, ee_z = [], [], []
        ee_qx, ee_qy, ee_qz, ee_qw = [], [], [], []
        positions, orientations = [], []
        
        for i in range(robot_state.shape[1]):
            ee_fk = robot_utils.forward_kinematic(robot_state[:,i])
            pos = copy.deepcopy(ee_fk[1])
            orientation_correction = np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1]]).T
            ori = copy.deepcopy(ee_fk[0]) @ orientation_correction
            positions.append(pos)
            orientations.append(ori)
            ori = R.from_matrix(ori).as_quat()

            ee_x.append(pos[0])
            ee_y.append(pos[1])
            ee_z.append(pos[2])
            ee_qx.append(ori[0])
            ee_qy.append(ori[1])
            ee_qz.append(ori[2])
            ee_qw.append(ori[3])

        com_estimate = False
        if com_estimate:
            # com_estimate enables us to verify the shift of CoM
            x_diff = np.mean(optitrack_x[:50])-np.mean(ee_x[:50])
            y_diff = np.mean(optitrack_y[:50])-np.mean(ee_y[:50])
            z_diff = np.mean(optitrack_z[:50])-np.mean(ee_z[:50])
            com = np.array((x_diff, y_diff, z_diff))
            #rot = np.array((optitrack_qx   ))
            print("Vector EE to object: " + str(np.round(com,3)) + " norm: " + str(np.round(np.linalg.norm(com),3)))
        else:
            com = np.array((0.0, 0.0, -com_offset))
        
        obj_pos = compute_object_position(positions, orientations, com)

        ee_theta = compute_correct_angle(np.array([ee_qx, ee_qy, ee_qz, ee_qw]), vect = np.array((0, 0, -1)))
        ee_theta = np.array(ee_theta).squeeze()
        ee_theta = np.unwrap(ee_theta*np.pi/180)*180/np.pi


        obj_x = obj_pos[:,0]
        obj_z = obj_pos[:,2]


        # Extract data
        t_interp = np.linspace(ee_t[0], ee_t[-1], ee_t.shape[0]) 
        time_estimation = time_slowing + optimal_time_after
        index_time = np.abs(t_interp - time_estimation).argmin()

        ee_x = interpolate.interp1d(ee_t, ee_x, kind='linear')(t_interp)
        ee_z = interpolate.interp1d(ee_t, ee_z, kind='linear')(t_interp)
        ee_theta = interpolate.interp1d(ee_t, ee_theta, kind='linear')(t_interp)
        ee_vx = savgol_filter(ee_x, window_length=window, polyorder=order, deriv=1, delta=np.mean(np.diff(t_interp)))
        ee_vz = savgol_filter(ee_z, window_length=window, polyorder=order, deriv=1, delta=np.mean(np.diff(t_interp)))
        ee_omega = savgol_filter(ee_theta, window_length=window, polyorder=order, deriv=1, delta=np.mean(np.diff(t_interp)))
        q_h = np.array((ee_x[index_time], ee_z[index_time], ee_theta[index_time]))
        v_h = np.array((ee_vx[index_time], ee_vz[index_time], ee_omega[index_time]))

        
        obj_x = interpolate.interp1d(ee_t, obj_x, kind='linear')(t_interp)
        obj_z = interpolate.interp1d(ee_t, obj_z, kind='linear')(t_interp)
        obj_theta = ee_theta
        obj_vx = savgol_filter(obj_x, window_length=window, polyorder=order, deriv=1, delta=np.mean(np.diff(t_interp)))
        obj_vz = savgol_filter(obj_z, window_length=window, polyorder=order, deriv=1, delta=np.mean(np.diff(t_interp)))
        obj_omega = savgol_filter(obj_theta, window_length=window, polyorder=order, deriv=1, delta=np.mean(np.diff(t_interp)))
        q_r = np.array((obj_x[index_time], obj_z[index_time], obj_theta[index_time]))- q_h
        v_r = np.array((obj_vx[index_time], obj_vz[index_time], obj_omega[index_time])) - v_h

        index_time_opti = np.abs(optitrack_t - time_estimation).argmin()
        q_o = np.array((optitrack_x[index_time_opti], optitrack_z[index_time_opti], optitrack_theta[index_time_opti]))
        v_o = np.array((optitrack_vx[index_time_opti], optitrack_vz[index_time_opti], optitrack_omega[index_time_opti]))
        
        q_o_trajectory, v_o_trajectory, t_o_trajectory = compute_object_trajectory(q_o, v_o, time_estimation, t_land)

        
        if not prediction_height is None:

            index_prediction = np.abs(optitrack_z[index_time_opti:] - prediction_height).argmin() + index_time_opti
            time_prediction = optitrack_t[index_prediction]
            q_pred = np.array((optitrack_x[index_prediction], optitrack_z[index_prediction], optitrack_theta[index_prediction]))
            v_pred = np.array((optitrack_vx[index_prediction], optitrack_vz[index_prediction], optitrack_omega[index_prediction]))
            
            q_pred_trajectory, v_pred_trajectory, t_pred_trajectory = compute_object_trajectory(q_pred, v_pred, time_prediction, t_land)
            x_pred_trajectory = q_pred_trajectory[:,0]
            z_pred_trajectory = q_pred_trajectory[:,1]
            theta_pred_trajectory = q_pred_trajectory[:,2]

            x_land, theta_land, t_land = landing_state(x_pred_trajectory, z_pred_trajectory, theta_pred_trajectory, t_pred_trajectory, target_height, time_slowing)




        # Append a dictionary representing the row
        rows.append({
            "damping": damping,
            "pitch": pitch,
            "speed": speed,
            "z_target": target_height,
            "com_offset": com_offset,
            "q_h_x": q_h[0],
            "q_h_z": q_h[1],
            "q_h_theta": q_h[2],
            "v_h_x": v_h[0],
            "v_h_z": v_h[1],
            "v_h_theta": v_h[2],

            "q_r_x": q_r[0],
            "q_r_z": q_r[1],
            "q_r_theta": q_r[2],
            "v_r_x": v_r[0],
            "v_r_z": v_r[1],
            "v_r_theta": v_r[2],

            "q_o_x": q_o[0],
            "q_o_z": q_o[1],
            "q_o_theta": q_o[2],
            "v_o_x": v_o[0],
            "v_o_z": v_o[1],
            "v_o_theta": v_o[2],

            "x_land": x_land,
            "theta_land": theta_land
        })

        if plot:
            fig, axs = plt.subplots(3, 2, figsize=(14, 12), sharex=True)

            # Plot x data (Position and Velocity)
            axs[0, 0].plot(ee_t, ee_x, label='EE X')
            axs[0, 0].plot(ee_t, obj_x, label='Obj X')
            axs[0, 0].plot(optitrack_t, optitrack_x, label='Optitrack X')
            axs[0, 0].plot(t_o_trajectory, q_o_trajectory[:,0], label='Optitrack estimated X')
            axs[0, 0].plot(t_pred_trajectory, q_pred_trajectory[:,0], label='Optitrack predicted X')
            axs[0, 0].scatter(t_land, x_land, marker='x', color='black', s=100, label='Predicted Landing X') 
            axs[0, 0].set_title('X Data (Position)')
            axs[0, 0].set_ylabel('X Value')
            axs[0, 0].legend()
            axs[0, 0].grid(True)
            axs[0, 0].axvline(x=time_slowing, color='b', linestyle='--', label="Slowing")
            axs[0, 0].axvline(x=time_estimation, color='r', linestyle='--', label="Estimation")

            axs[0, 1].plot(ee_t, ee_vx, label='EE Vx')
            axs[0, 1].plot(ee_t, obj_vx, label='Obj Vx')
            axs[0, 1].plot(optitrack_t, optitrack_vx, label='Optitrack Vx')
            axs[0, 1].plot(t_o_trajectory, v_o_trajectory[:,0], label='Optitrack estimated Vx')
            axs[0, 1].plot(t_pred_trajectory, v_pred_trajectory[:,0], label='Optitrack predicted Vx')
            axs[0, 1].set_title('X Data (Velocity)')
            axs[0, 1].set_ylabel('Vx Value')
            axs[0, 1].legend()
            axs[0, 1].grid(True)
            axs[0, 1].axvline(x=time_slowing, color='b', linestyle='--', label="Slowing")
            axs[0, 1].axvline(x=time_estimation, color='r', linestyle='--', label="Estimation")

            # Plot z data (Position and Velocity)
            axs[1, 0].plot(ee_t, ee_z, label='EE Z')
            axs[1, 0].plot(ee_t, obj_z, label='Obj Z')
            axs[1, 0].plot(optitrack_t, optitrack_z, label='Optitrack Z')
            axs[1, 0].plot(t_o_trajectory, q_o_trajectory[:,1], label='Optitrack estimated Z')
            axs[1, 0].plot(t_pred_trajectory, q_pred_trajectory[:,1], label='Optitrack predicted Z')
            axs[1, 0].set_title('Z Data (Position)')
            axs[1, 0].set_ylabel('Z Value')
            axs[1, 0].legend()
            axs[1, 0].grid(True)
            axs[1, 0].axvline(x=time_slowing, color='b', linestyle='--', label="Slowing")
            axs[1, 0].axvline(x=time_estimation, color='r', linestyle='--', label="Estimation")

            axs[1, 1].plot(ee_t, ee_vz, label='EE Vz')
            axs[1, 1].plot(ee_t, obj_vz, label='Obj Vz')
            axs[1, 1].plot(optitrack_t, optitrack_vz, label='Optitrack Vz')
            axs[1, 1].plot(t_o_trajectory, v_o_trajectory[:,1], label='Optitrack estimated Vz')
            axs[1, 1].plot(t_pred_trajectory, v_pred_trajectory[:,1], label='Optitrack predicted Vz')
            axs[1, 1].set_title('Z Data (Velocity)')
            axs[1, 1].set_ylabel('Vz Value')
            axs[1, 1].legend()
            axs[1, 1].grid(True)
            axs[1, 1].axvline(x=time_slowing, color='b', linestyle='--', label="Slowing")
            axs[1, 1].axvline(x=time_estimation, color='r', linestyle='--', label="Estimation")

            # Plot theta data (Position and Angular Velocity)
            axs[2, 0].plot(ee_t, ee_theta, label='EE Theta')
            axs[2, 0].plot(ee_t, obj_theta, label='Obj Theta')
            axs[2, 0].plot(optitrack_t, optitrack_theta, label='Optitrack Theta')
            axs[2, 0].scatter(t_land, theta_land, marker='x', color='black', s=100, label='Predicted Landing X') 
            axs[2, 0].plot(t_o_trajectory, q_o_trajectory[:,2], label='Optitrack estimated Theta')
            axs[2, 0].plot(t_pred_trajectory, q_pred_trajectory[:,2], label='Optitrack predicted Theta')
            axs[2, 0].set_title('Theta Data (Position)')
            axs[2, 0].set_xlabel('Time')
            axs[2, 0].set_ylabel('Theta Value')
            axs[2, 0].legend()
            axs[2, 0].grid(True)
            axs[2, 0].axvline(x=time_slowing, color='b', linestyle='--', label="Slowing")
            axs[2, 0].axvline(x=time_estimation, color='r', linestyle='--', label="Estimation")

            axs[2, 1].plot(ee_t, ee_omega, label='EE Omega')
            axs[2, 1].plot(ee_t, obj_omega, label='Obj Omega')
            axs[2, 1].plot(optitrack_t, optitrack_omega, label='Optitrack Omega')
            axs[2, 1].plot(t_o_trajectory, v_o_trajectory[:,2], label='Optitrack estimated Omega')
            axs[2, 1].plot(t_pred_trajectory, v_pred_trajectory[:,2], label='Optitrack predicted Omega')
            axs[2, 1].set_title('Theta Data (Angular Velocity)')
            axs[2, 1].set_xlabel('Time')
            axs[2, 1].set_ylabel('Omega Value')
            axs[2, 1].legend()
            axs[2, 1].grid(True)
            axs[2, 1].axvline(x=time_slowing, color='b', linestyle='--', label="Slowing")
            axs[2, 1].axvline(x=time_estimation, color='r', linestyle='--', label="Estimation")

            # Adjust layout and show the plot
            plt.tight_layout()
            plt.show(block=False)
            plt.pause(0.001)

    df = pd.DataFrame(rows)
    print("Parameters extracted")
    return df


  
def delete_outliers(df):
    size_initial = df.shape[0]

    # Add rules to delete outliers
    df = df[df['theta_land'] > 0]
    #df = df[df['damping'] != 0.6]
    #df = df[df['damping'] != 1.0]

    size_final = df.shape[0]
                          
    print("Deleted " + str(size_initial - size_final) + " outliers")

    return df

def extract_bags(folder_path):

    # List the files in the folder
    csv_files = [
        os.path.join(root, f)
        for root, _, files in os.walk(folder_path)
        for f in files
        if "pitch" in f and "damping" in f and "speed" in f and f.endswith('.csv')
    ]

    npz_files = []
    npz_files_parameters = []

    data = []
    data_parameter = []

    # Read each CSV file into a numpy array, extract parameters, and store them in lists
    missing_num = 0
    for file in csv_files:
        npz_file = os.path.join(os.path.dirname(file), 'log/log.npz')  
        # complain the index and the name of the missing npz file
        if not os.path.exists(npz_file):
            print("Missing npz file: ", npz_file)
            missing_num += 1
            continue
        else:
            npz_files.append(npz_file)
            npz_files_parameters.append(extract_params(os.path.basename(file)))
    #print("missing number: ", missing_num)

    for n in range(len(npz_files)):
        data.append(np.load(npz_files[n]))
        data_parameter.append(npz_files_parameters[n])

    return data, data_parameter

def models_plot_and_results(df):
    step1 = df[['damping', 'pitch', 'speed', 'z_target', 'com_offset']]
    step2 = df[['q_h_x', 'q_h_z', 'q_h_theta',
                'v_h_x', 'v_h_z', 'v_h_theta',
                'q_r_x', 'q_r_z', 'q_r_theta',
                'v_r_x', 'v_r_z', 'v_r_theta']]
    step3 = df[['q_o_x', 'q_o_z', 'q_o_theta', 
                'v_o_x', 'v_o_z', 'v_o_theta']]
    step4 = df[['x_land','theta_land']]
    

    margin = [1.0,2,0.6,7.7]
    margin = [1.0,1.7,1,8]
    
    target_x_land = 1.4  # Example value for landing position
    target_theta_land = 360  # Example value for landing angle in radians

    # Create step4_target as a DataFrame with the same columns as step4
    step4_target = pd.DataFrame({
        'x_land': [target_x_land],
        'theta_land': [target_theta_land]
    })

    #"VerticesOuterCube", "InnerCube", "EdgeOuterCube", "Full"
    # subset_model = "VerticesOuterCube"
    subset_model = "InnerCube"
    # subset_model = "EdgeOuterCube"
    # subset_model = "Full"
    
    print(df.head())
    
    df_training = model_subset(df, subset=subset_model).groupby(['damping','pitch', 'speed']).mean().reset_index()
    df_test = model_subset(df, subset=subset_model, reversed=True).groupby(['damping','pitch', 'speed']).mean().reset_index()
    
    print(df_training.head())
    print(df_test.head())
    models = Models(df_training, type = "GPR")

    plot_result = False
    print_result = True

    # MODEL 1
    #if plot_result:
    #    models.plot_data(title="Data", margin=margin)
    models.m_avg.results(title="Model Average (Benchmark)", plot = plot_result, print_result=print_result, margin=margin, df=df_test)
    models.m1.results(title="Model 1 training set", plot = plot_result, print_result=print_result, margin=margin, test_set = df_training)
    models.m1.results(title="Model 1 testing set", plot = plot_result, print_result=print_result, margin=margin, test_set = df_test)
    models.m2.results(title="Model 2 training set", plot = plot_result, print_result=print_result, margin=margin, test_set = df_training)
    models.m2.results(title="Model 2 testing set", plot = plot_result, print_result=print_result, margin=margin, test_set = df_test)
    #models.m3.results(title="Model 3", plot = plot_result, print_result=print_result, margin=margin)


    

    print("End")

if __name__ == "__main__":
    # PARAMETERS
    com_offsets = np.linspace(0.11, 0.13, 11)
    com_offsets = [0.12]
    errors_x_land = []

    errors_theta_land = []

    log_path = os.path.join(os.path.dirname(__file__), "../") + 'analysis/log_251104_0.12_com_18_throws/Robot_Throwing_Experiments'
    data1, data_parameter1 = extract_bags(log_path)
    print(data1)
    print(data_parameter1)
    for com_offset in com_offsets:
        df1 = extract_parameters(data1, data_parameter1, com_offset, plot = False, prediction_height=prediction_height)

        
        # log_path = dir_path + "/../analysis/log_1807"
        # folder_path = log_path + "/traj_csvs"
        # npz_path = log_path + "/bag_npzs"
        # data2, data_parameter2 = extract_bags(folder_path, npz_path)
        # com_offset = 0.175
        # df2 = extract_parameters(data2, data_parameter2, com_offset)


        df = pd.concat([df1], axis=0, ignore_index=True)
        df = delete_outliers(df)

        df.to_csv(log_path + '/landing_pose.csv', index=False)
        print("Saved to " + log_path + '/landing_pose.csv')



        step3 = df[['q_o_x', 'q_o_z', 'q_o_theta', 
                'v_o_x', 'v_o_z', 'v_o_theta']]
        step4 = df[['x_land','theta_land']]

        step4_predicted = _compute_landing_state(step3)

        step4 = step4.reset_index(drop=True)
        step4_predicted = step4_predicted.reset_index(drop=True)

        residuals_x_land = step4['x_land'] - step4_predicted['x_land']
        residuals_theta_land = step4['theta_land'] - step4_predicted['theta_land']

        error_x_land = np.average(residuals_x_land)
        std_x_land = np.std(residuals_x_land)
        error_theta_land = np.average(residuals_theta_land)
        std_theta_land = np.std(residuals_theta_land)

        print(f"X     error + std dev : {error_x_land:.3f} +- {std_x_land:.3f}")
        print(f"Theta error + std dev : {error_theta_land:.3f} +- {std_theta_land:.3f}")
        print(f"Max error X: {np.max(np.abs(residuals_x_land))}")

    # Plot X error
    # plt.plot(com_offsets, errors_x_land, label="X Error", marker='o')

    # # Labels and legend
    # plt.xlabel("CoM Offset")
    # plt.ylabel("Error")
    # plt.title("Errors vs CoM Offset")
    # plt.legend()
    # plt.grid(True)

    # plt.show()
    
    models_plot_and_results(df)

    print("End")
