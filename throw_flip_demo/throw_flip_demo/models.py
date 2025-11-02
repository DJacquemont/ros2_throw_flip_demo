import time
from enum import Enum
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator

from sklearn.svm import SVR
from sklearn.neighbors import KNeighborsRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel as C
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor

from scipy.optimize import minimize, differential_evolution
from scipy.spatial import Delaunay

'''
Format of panda dataframes for models:

step1 = df[['damping', 'pitch', 'speed', 'z_target', 'com_offset']]

step2 = df[['q_h_x', 'q_h_z', 'q_h_theta',
            'v_h_x', 'v_h_z', 'v_h_theta',
            'q_r_x', 'q_r_z', 'q_r_theta',
            'v_r_x', 'v_r_z', 'v_r_theta']]

step3 = df[['q_o_x', 'q_o_z', 'q_o_theta', 
            'v_o_x', 'v_o_z', 'v_o_theta']]

step4 = df[['x_land','theta_land']]
'''

# TODO Refactor _train_models
# TODO Avoid Repeated Initialization of SVR Models


class TransferMethod(Enum):
    PERFECT_TRANSFERT = "perfect transfert"
    DAMPING = "damping"

class Config():
    sigma_x = 0.05
    sigma_theta = 45
    target_height = 0.0

    #TODO : Define bounds for optimization: change CoM during learning? Note that Z target is also currently fixed
    bounds = [(0.2, 1.4), # Damping
                (0.2, 0.8), # Pitch
                (0.85, 1.15), # Speed
                (0, 0),
                (0.12, 0.12)]
    initial_guess = np.mean(bounds, axis=1)
    method = TransferMethod.DAMPING

    # TODO optimize these values (Model 3) once we have more data
    omega_coef = 1.3082
    velocity_coef = 0.0075

class Models():
    def __init__(self, df, type = "GPR"):
        step1 = df[['damping', 'pitch', 'speed', 'z_target', 'com_offset']]
        step2 = df[['q_h_x', 'q_h_z', 'q_h_theta',
                    'v_h_x', 'v_h_z', 'v_h_theta',
                    'q_r_x', 'q_r_z', 'q_r_theta',
                    'v_r_x', 'v_r_z', 'v_r_theta']]
        step3 = df[['q_o_x', 'q_o_z', 'q_o_theta', 
                    'v_o_x', 'v_o_z', 'v_o_theta']]
        step4 = df[['x_land','theta_land']]
        self.step1 = step1
        self.step4 = step4
        self.m_avg = ModelAverage(step1, step2, step3, step4)
        self.step1_average = self.m_avg.step1_average
        self.step4_average = self.m_avg.step4_average
        


        self.m1 = Model1(step1, step4, type)
        self.m2 = Model2(step1, step3, step4, type)
        self.m3 = Model3(step1, step2, step4, omega_coef = Config.omega_coef, velocity_coef = Config.velocity_coef)

    def plot_data(self, title, margin):
        _plot_target_state(title, margin, step1=self.step1, step4=self.step4)

class Model1():
    # Model 1: Predict step4 from step1 using SVR
    def __init__(self, step1, step4, type):
        # Initial training
        self.name = "Model 1"
        self.type = type
        self.models14 = {}
        self.step1 = step1
        self.step4 = step4
        self._train_models(step1, step4)
        self.step1_columns = step1.columns
        self.step4_columns = step4.columns

        self.length_initial_data = len(self.step1)
        self.length_new_data = 0
    

    def _train_models(self, step1, step4):
        self.models14 = {}
        if self.type == "SVR":
            kernel = 'poly' # poly seems to work better for angle
            degree = 3
            for target in step4.columns:
                svr = SVR(kernel=kernel, degree=degree)
                svr.fit(step1, step4[target], sample_weight=None)
                self.models14[target] = svr
        elif self.type == "KNN":
            for target in step4.columns:
                # Create and train KNN regressor
                knn = KNeighborsRegressor(n_neighbors=10)
                knn.fit(step1, step4[target])
                self.models14[target] = knn
        elif self.type == "GPR":
            # Define kernel for GPR
            kernel = C(1.0, (1e-2, 1e2)) * RBF(1.0, (1e-2, 1e2))
            for target in step4.columns:
                gpr = GaussianProcessRegressor(kernel=kernel, n_restarts_optimizer=10)
                gpr.fit(step1, step4[target])
                self.models14[target] = gpr
        elif self.type == "RF":
            for target in step4.columns:
                rf = RandomForestRegressor(
                    n_estimators=100,  # Number of trees in the forest
                    max_depth=None,    # Maximum depth of the tree (None = full depth)
                    random_state=42,   # Ensures reproducibility
                    n_jobs=-1          # Use all available cores for training
                )
                rf.fit(step1, step4[target])
                self.models14[target] = rf
        elif self.type == "GBM":  # Add Gradient Boosting Regressor
            for target in step4.columns:
                gbm = GradientBoostingRegressor(
                    n_estimators=100,  # Number of boosting stages
                    learning_rate=0.1,  # Step size shrinkage
                    max_depth=3,  # Maximum depth of the individual regression estimators
                    random_state=42  # Ensures reproducibility
                )
                gbm.fit(step1, step4[target])
                self.models14[target] = gbm

    def retrain(self, df):
        self.step1 = df[['damping', 'pitch', 'speed', 'z_target', 'com_offset']]
        self.step4 = df[['x_land','theta_land']]
        # Retrain the model
        self._train_models(self.step1, self.step4)


    def predict(self, step1, df_desired_pose=None):
        if self.type == "Delaunay":
            return df_desired_pose
        step4_predicted = pd.DataFrame(columns=self.step4_columns)
        for target in self.models14.keys():
            step4_predicted[target] = self.models14[target].predict(step1)
        return step4_predicted


    def inverse_predict(self, step4_target, df=None, dict_prev=None, bool_transfer=False, i_iter=None, df_iter=None):
        if self.type == "Delaunay":
            return self._inverse_predict_delaunay(step4_target, df, dict_prev, bool_transfer, i_iter, df_iter)
        else:

            # Define the loss function
            def loss_function(step1_values):
                # Convert the step1_values array into a DataFrame with appropriate columns
                step1_df = pd.DataFrame([step1_values], columns=self.step1_columns)

                # Predict step4 using the current step1_values
                step4_predicted = self.predict(step1_df)
                error_x = np.linalg.norm((step4_predicted['x_land'] - step4_target['x_land'])/Config.sigma_x)
                error_theta = np.linalg.norm((step4_predicted['theta_land'] - step4_target['theta_land'])/Config.sigma_theta)
                
                return error_x + error_theta
            
            

            # Run optimization
            result = minimize(
                loss_function,
                x0=Config.initial_guess,
                method='Nelder-Mead',
                bounds=Config.bounds,  # Adjust bounds as needed
                options={'disp': False}  # Disable verbose output
            )
            # print("Optimizing")
            # result = differential_evolution(
            #     loss_function,
            #     bounds=Config.bounds,
            #     strategy='best1bin',
            #     maxiter=100,
            #     tol=1e-6
            # )


            # Check if optimization was successful
            if not result.success:
                raise ValueError(f"Optimization failed: {result.message}")

            # Convert the optimized step1_values back into a DataFrame
            step1_predicted = pd.DataFrame([result.x], columns=self.step1_columns)
            return step1_predicted

    def _inverse_predict_delaunay(self, target, df, dict_prev=None, bool_transfer=False, i_iter=None, df_iter=None):
        # target_threshold = np.array([0.05, 0.25*np.pi]) 
        # poses = df[['x_land', 'theta_land']].values
        # commands = df[['damping', 'pitch', 'speed']].values
        # delta = poses - target.values
        # delta_threshold = delta / target_threshold
        # distances =  np.linalg.norm(delta_threshold, axis=1)

        target_threshold_rad = np.array([0.05, 0.25*np.pi]) 
        # determine threshold by range of data
        # x_range = np.max(df['x_land']) - np.min(df['x_land'])
        # theta_range = np.max(df['theta_land']) - np.min(df['theta_land'])
        # target_threshold_rad = np.array([x_range/10, theta_range/10])
        poses_rad = df[['x_land', 'theta_land']].values
        poses_rad[:, 1] = poses_rad[:, 1] * np.pi / 180        
        commands = df[['damping', 'pitch', 'speed']].values
        desired_pose_rad = np.zeros(2)
        desired_pose_rad[0] = target['x_land']
        desired_pose_rad[1] = target['theta_land'] * np.pi / 180
        delta = poses_rad - desired_pose_rad
        delta = delta / target_threshold_rad
        distances =  np.linalg.norm(delta, axis=1)

        if i_iter == 0 or i_iter > 1:
            nearest_indices = np.argsort(distances)[:3]
            nearest_commands = commands[nearest_indices]
            nearest_poses = poses_rad[nearest_indices]
            nearest_deltas = delta[nearest_indices]
        else:
            nearest_indices = np.argsort(distances)[[0, 1, 4]]
            nearest_commands = commands[nearest_indices]
            nearest_poses = poses_rad[nearest_indices]
            nearest_deltas = delta[nearest_indices]


        print("i_iter: ", i_iter)
        print("NEAR DELTAs: ", nearest_deltas)
        print("NEAR DISTANCES: ", distances[nearest_indices])

        print("THE NEAREST COMMAND: ", nearest_commands[0])
        print("THE NEAREST POSE: ", nearest_poses[0][0], nearest_poses[0][1]*180/np.pi)

        selected_near_commands = np.zeros_like(nearest_commands)
        selected_near_poses = np.zeros_like(nearest_poses)
        selected_near_deltas = np.zeros_like(nearest_deltas)
        selected_distances = np.zeros_like(distances[:3])

        if dict_prev is not None and i_iter > 1:
            # previous iteration
            prev_nearest_commands = dict_prev['nearest_commands']
            prev_nearest_poses = dict_prev['nearest_poses']
            prev_trial_command = dict_prev['trial_command']
            prev_trial_pose = dict_prev['trial_pose']

            prev_deltas_normalized = (prev_nearest_poses - prev_trial_pose) / target_threshold_rad
            prev_distances = np.linalg.norm(prev_deltas_normalized, axis=1)

            prev_tral_delta_normalized = (prev_trial_pose - desired_pose_rad) / target_threshold_rad
            prev_trial_distance = np.linalg.norm(prev_tral_delta_normalized)

            if prev_trial_distance - prev_distances[2] > -0.2:
                print("Not making progress, change the support set...")
                # selected_near_commands[:1] = nearest_commands[:1]
                # selected_near_poses[:1] = nearest_poses[:1]
                # selected_near_deltas[:1] = nearest_deltas[:1]
                # selected_distances[:1] = distances[:1]
                sorted_distance = np.argsort(distances)
                df_size = len(df)

                # # put the second nearest command
                # for i in np.arange(1, df_size):
                #     tmp_command = commands[sorted_distance[i]]
                #     if np.isclose(tmp_command, prev_trial_command).all():
                #         continue
                #     else:
                #         selected_near_commands[1] = tmp_command
                #         selected_near_poses[1] = poses_rad[sorted_distance[i]]
                #         selected_near_deltas[1] = delta[sorted_distance[i]]
                #         selected_distances[1] = distances[sorted_distance[i]]
                #         break
                selected_near_commands[:2] = prev_nearest_commands[:2]
                selected_near_poses[:2] = prev_nearest_poses[:2]
                # selected_near_deltas[:2] = prev_nearest_poses[:2]
                # put the third nearest command
                for i in np.arange(1, df_size):
                    tmp_command = commands[sorted_distance[i]]
                    command_ranges = [1.2, 0.6, 0.3]
                    command_diff_normalized = (tmp_command - prev_trial_command) / command_ranges
                    command_diff_normalized1 = (tmp_command - prev_nearest_commands[1]) / command_ranges
                    command_diff_normalized2 = (tmp_command - prev_nearest_commands[2]) / command_ranges
                    if np.linalg.norm(command_diff_normalized, ord=np.inf) > 0.3 \
                        and np.linalg.norm(command_diff_normalized1, ord=np.inf) > 0.3 \
                        and np.linalg.norm(command_diff_normalized2, ord=np.inf) > 0.3:
                        selected_near_commands[2] = tmp_command
                        selected_near_poses[2] = poses_rad[sorted_distance[i]]
                        selected_near_deltas[2] = delta[sorted_distance[i]]
                        selected_distances[2] = distances[sorted_distance[i]]
                        break
                print("Previous commands: ", prev_nearest_commands)
                print("Previous poses: ", prev_nearest_poses)
                print("Previous distance: ", prev_distances)
                print("Previous trial command: ", prev_trial_command)
                print("Previous trial pose: ", prev_trial_pose)
                print("Previous trial distance: ", prev_trial_distance)
                print("################################################")
                print("Selected commands: ", selected_near_commands)
                print("Selected poses: ", selected_near_poses)
                print("Selected errors: ", selected_near_deltas)

                # Update the quantities
                nearest_commands = selected_near_commands
                nearest_poses = selected_near_poses
                nearest_deltas = selected_near_deltas

        delta_commmand_1 = nearest_commands[1] - nearest_commands[0]
        delta_commmand_2 = nearest_commands[2] - nearest_commands[0]
        delta_pose_1 = nearest_poses[1] - nearest_poses[0]
        delta_pose_2 = nearest_poses[2] - nearest_poses[0]

        min_alpha = -0.5
        max_alpha = 0.5
        # Use mesh to generate the candidate commands
        alpha1 = np.linspace(min_alpha, max_alpha, 1000)
        alpha2 = np.linspace(min_alpha, max_alpha, 1000)
        mesh_alpha1, mesh_alpha2 = np.meshgrid(alpha1, alpha2)
        mesh_weights = np.c_[mesh_alpha1.ravel(), mesh_alpha2.ravel()]
        delta_commands = np.dot(mesh_weights, np.array([delta_commmand_1, delta_commmand_2]))

        pred_delta_poses = np.dot(mesh_weights, np.array([delta_pose_1, delta_pose_2]))
        pred_poses = pred_delta_poses + nearest_poses[0]
        new_commands = delta_commands + nearest_commands[0]

        min_damping = 0.2
        max_damping = 1.4
        min_pitch = 0.2-0.05
        max_pitch = 0.8+0.05
        min_speed = 0.85-0.05
        max_speed = 1.15+0.05

        # filter obtain the commands that are within the bounds, 0 - damping, 1 - pitch, 2 - speed
        feasible_indices = np.where((new_commands[:, 0] >= min_damping) & (new_commands[:, 0] <= max_damping) \
                                    & (new_commands[:, 1] >= min_pitch) & (new_commands[:, 1] <= max_pitch) \
                                    & (new_commands[:, 2] >= min_speed) & (new_commands[:, 2] <= max_speed))[0]

        mesh_weights = mesh_weights[feasible_indices]
        new_commands = new_commands[feasible_indices]
        pred_delta_poses = pred_delta_poses[feasible_indices]
        pred_poses = pred_poses[feasible_indices]

        predictions1_landing_poses_deg = np.zeros_like(pred_poses)
        predictions1_landing_poses_deg[:, 0] = pred_poses[:, 0]
        predictions1_landing_poses_deg[:, 1] = pred_poses[:, 1] * 180 / np.pi

        desired_pose_deg = target.values.squeeze()
        desired_pose_rad = np.zeros_like(desired_pose_deg)
        desired_pose_rad[0] = desired_pose_deg[0]
        desired_pose_rad[1] = desired_pose_deg[1] * np.pi / 180
        errors1 = pred_poses - desired_pose_rad
        errors1_normalized = errors1 / target_threshold_rad
        # Extract the commands that close to the desired pose
        # extract the commands that have the smallest error
        min_error_idx = np.argmin(np.linalg.norm(errors1_normalized, axis=1))
        min_error = np.linalg.norm(errors1_normalized[min_error_idx])
        print("Predicted min distance: ", min_error)
        print("Predicted error (Normalized): ", errors1_normalized[min_error_idx])
        print("Min error (deg): ", errors1[min_error_idx][0], errors1[min_error_idx][1]*180/np.pi)
        print("nearest commands: ", nearest_commands)
        print("nearest poses: ", nearest_poses)
        print("Predicted command: ", new_commands[min_error_idx])
        print("Predicted pose: ", predictions1_landing_poses_deg[min_error_idx][0], predictions1_landing_poses_deg[min_error_idx][1])
        new_command = new_commands[min_error_idx]

        df_experiment_param = pd.DataFrame([[new_command[0], new_command[1], new_command[2], 0.0, 0.12]], columns=self.step1_columns)
        cur_neighbors = {'nearest_commands': nearest_commands, 'nearest_poses': nearest_poses}
        return df_experiment_param, cur_neighbors



        # print("THE NEAREST DISTANCE: ", distances[0])

        # max_trials = 10
        # for trial in range(max_trials):
        #     # Find the 3 nearest neighbors
        #     nearest_indices = np.argsort(distances)[:3 + trial]
        #     nearest_commands = commands[nearest_indices]
        #     nearest_poses = poses_rad[nearest_indices]
            
        #     # Perform Delaunay triangulation
        #     delaunay_tri = Delaunay(nearest_poses)
            
        #     # Check if the desired pose is inside any of the triangles
        #     simplex = delaunay_tri.find_simplex(desired_pose_rad)
        #     if simplex >= 0:
        #         # Get the indices of the vertices of the triangle containing the desired pose
        #         triangle_indices = delaunay_tri.simplices[simplex]
        #         print("Found a valid triangle after", trial, "trials")
        #         return self._compute_delaunay(delaunay_tri, target, nearest_commands[triangle_indices], simplex, nearest_poses[triangle_indices], df, dict_prev)
        # print("Not found a valid triangle after", trial, "trials: outside the triangle")

        # # max_trials_x = 10
        # # nearest_commands = np.zeros((3, 3))
        # # nearest_poses = np.zeros((3, 2))
        # """
        # # # find 3 closest points such that at least we are interpolating x_land
        # # for trial in range(max_trials_x):
        # #     candidate_indices = np.argsort(distances)[:3 + trial]
        # #     candidate_commands = commands[nearest_indices]
        # #     candidate_poses = poses_rad[nearest_indices]
        # #     if np.min(candidate_poses[:, 0]) < target['x_land'] and np.max(candidate_poses[:, 0]) > target['x_land']:
        # #         # select the 3 closest points that have x_land within the range
        # #         close_poses = candidate_poses[np.where((candidate_poses[:, 0] < target['x_land']))]
        # #         # sort the close_poses by x_land and select the closest 3
        # #         nearest_commands[0] =  
        # #         break
        # """
        # # If no valid triangle is found, use the 3 closest points for interpolation
        # nearest_indices = np.argsort(distances)[:3]
        # nearest_commands = commands[nearest_indices]
        # nearest_poses = poses_rad[nearest_indices]
        # nearest_deltas = delta[nearest_indices]

        # print("NEAR DELTAs: ", nearest_deltas)
        # print("NEAR DISTANCES: ", distances[nearest_indices])

        # print("THE NEAREST COMMAND: ", nearest_commands[0])
        # print("THE NEAREST POSE: ", nearest_poses[0])
        # # print("THE NEAREST DISTANCE: ", distances[0])
        # # Perform Delaunay triangulation on these 3 closest points to use for extrapolation
        # delaunay_tri = Delaunay(nearest_poses)
        # simplex = 0  # Since we know we have only one triangle now

        # return self._compute_delaunay(delaunay_tri, target, nearest_commands, simplex, nearest_poses, df, dict_prev)
        
    def _compute_delaunay(self,delaunay_tri, target, nearest_commands, simplex, nearest_poses, df, dict_prev=None):
        
        # triangulation can not be used for extrapolation
        """
        transform = delaunay_tri.transform[simplex, 1:]
        desired_pose_rad = np.zeros(2)
        desired_pose_rad[0] = target['x_land']
        desired_pose_rad[1] = target['theta_land'] * np.pi / 180

        delta = desired_pose_rad - delaunay_tri.transform[simplex, 0]

        b = np.dot(transform, delta.T)
        barycentric_coords = np.concatenate([np.squeeze(b), [1 - b.sum()]])
        
        # Compute the new command using barycentric interpolation
        new_command = np.dot(barycentric_coords, nearest_commands)
        new_command = np.squeeze(new_command)
        # experiment param
        df_experiment_param = pd.DataFrame([[new_command[0], new_command[1], new_command[2], 0.0, 0.12]], columns=self.step1_columns)
        print("nearest commands: ", nearest_commands)
        print("Predicted command: ", new_command)
        import pdb; pdb.set_trace()
        """
        st = time.time()
        target_threshold_rad = np.array([0.05, 0.25*np.pi]) 
        # prepare alpha mesh
        min_alpha = -0.5
        max_alpha = 1.5
        # Use mesh to generate the candidate commands
        alpha1 = np.linspace(min_alpha, max_alpha, 1000)
        alpha2 = np.linspace(min_alpha, max_alpha, 1000)
        mesh_alpha1, mesh_alpha2 = np.meshgrid(alpha1, alpha2)
        mesh_alpha3 = 1 - mesh_alpha1 - mesh_alpha2
        mesh_weights = np.c_[mesh_alpha1.ravel(), mesh_alpha2.ravel(), mesh_alpha3.ravel()]
        # filter out weights with negative values
        mesh_weights = mesh_weights[(mesh_weights >= min_alpha).all(axis=1)]
        mesh_weights = mesh_weights[(mesh_weights <= max_alpha).all(axis=1)]

        new_commands = np.dot(mesh_weights, nearest_commands)
        min_damping = 0.2
        max_damping = 1.4
        min_pitch = 0.2-0.05
        max_pitch = 0.8+0.05
        min_speed = 0.85-0.05
        max_speed = 1.15+0.05

        # filter obtain the commands that are within the bounds, 0 - damping, 1 - pitch, 2 - speed
        feasible_indices = np.where((new_commands[:, 0] >= min_damping) & (new_commands[:, 0] <= max_damping) \
                                    & (new_commands[:, 1] >= min_pitch) & (new_commands[:, 1] <= max_pitch) \
                                    & (new_commands[:, 2] >= min_speed) & (new_commands[:, 2] <= max_speed))[0]

        mesh_weights = mesh_weights[feasible_indices]
        new_commands = new_commands[feasible_indices]

        # if dict_prev is None:
        #     # select the good energy level to start with

        if dict_prev is not None:
            # additional filter to avoid the same command as the previous trial
            # previous iteration
            prev_nearest_commands = dict_prev['nearest_commands']
            prev_nearest_poses = dict_prev['nearest_poses']
            prev_trial_command = dict_prev['trial_command']
            prev_trial_pose = dict_prev['trial_pose']
            # conditions to consider:
            # 1. if the prev_trial_pose is closer to the target than the nearest_poses 
            #    --> making progress, continue (with the same pitch direction)
            # 2. if the prev_trial_pose is further from the target than the nearest_poses 
            #    --> not making progress, same set of nearest_poses
            #    --> change the pitch direction: compare the prev_trial_command with the nearest_commands
            
            # # if the nearest_commands are the same as the prev_nearset_commands, then change the pitch direction
            # if np.isclose(nearest_commands, prev_nearest_commands).all():
            #     # get the previous pitch direction
            #     prev_deltas_normalized = (prev_nearest_poses - prev_trial_pose) / target_threshold_rad
            #     prev_distances = np.linalg.norm(prev_deltas_normalized, axis=1)
            #     prev_closest_idx = np.argmin(prev_distances)
            #     prev_closest_pitch = prev_nearest_commands[prev_closest_idx][1]
            #     prev_trial_pitch = prev_trial_command[1]
            #     if np.isclose(prev_closest_pitch, prev_trial_pitch):
            #         # force to explore the other pitch direction
            #         valid_indices = np.where((new_commands[:, 1] > prev_trial_pitch+0.1) or (new_commands[:, 1] < prev_trial_pitch-0.1))[0]
            #         mesh_weights = mesh_weights[valid_indices]
            #         new_commands = new_commands[valid_indices]
            #     elif prev_closest_pitch < prev_trial_pitch:
            #         # force to explore the smaller pitch direction
            #         valid_indices = np.where(new_commands[:, 1] < prev_closest_pitch)[0]
            #         mesh_weights = mesh_weights[valid_indices]
            #         new_commands = new_commands[valid_indices]
            #     else:
            #         # force to explore the larger pitch direction
            #         valid_indices = np.where(new_commands[:, 1] > prev_closest_pitch)[0]
            #         mesh_weights = mesh_weights[valid_indices]
            #         new_commands = new_commands[valid_indices]

                
        predictions1_landing_poses_rad = np.dot(mesh_weights, nearest_poses)
        predictions1_landing_poses_deg = np.zeros_like(predictions1_landing_poses_rad)
        predictions1_landing_poses_deg[:, 0] = predictions1_landing_poses_rad[:, 0]
        predictions1_landing_poses_deg[:, 1] = predictions1_landing_poses_rad[:, 1] * 180 / np.pi

        desired_pose_deg = target.values.squeeze()
        desired_pose_rad = np.zeros_like(desired_pose_deg)
        desired_pose_rad[0] = desired_pose_deg[0]
        desired_pose_rad[1] = desired_pose_deg[1] * np.pi / 180
        errors1 = predictions1_landing_poses_rad - desired_pose_rad
        errors1_normalized = errors1 / target_threshold_rad
        # Extract the commands that close to the desired pose
        # extract the commands that have the smallest error
        min_error_idx = np.argmin(np.linalg.norm(errors1_normalized, axis=1))
        min_error = np.linalg.norm(errors1_normalized[min_error_idx])
        print("Solving time: ", time.time() - st)
        print("Min error (deg): ", errors1[min_error_idx][0], errors1[min_error_idx][1]*180/np.pi)
        print("nearest commands: ", nearest_commands)
        print("nearest poses: ", nearest_poses)
        print("Predicted command: ", new_commands[min_error_idx])
        print("Predicted pose: ", predictions1_landing_poses_deg[min_error_idx][0], predictions1_landing_poses_deg[min_error_idx][1])
        new_command = new_commands[min_error_idx]

        df_experiment_param = pd.DataFrame([[new_command[0], new_command[1], new_command[2], 0.0, 0.12]], columns=self.step1_columns)
        cur_neighbors = {'nearest_commands': nearest_commands, 'nearest_poses': nearest_poses}
        return df_experiment_param, cur_neighbors


    def results(self, title, plot = True, print_result=True, margin=None, test_set = None, delaunay_pose=None, desired_pose=None):
        

        if test_set is not None:
            X = test_set[['damping', 'pitch', 'speed', 'z_target', 'com_offset']]
            Y = test_set[['x_land', 'theta_land']]
        else:
            X = self.step1
            Y = self.step4

        if self.type == "Delaunay":
            Y_est = Y
        else:
            Y_est = self.predict(X)
        print("")
        print(title + " results: ")
        if plot:
            _plot_target_state(title, margin, X, Y_est, delaunay_pose, desired_pose)
        if print_result: 
            _print_results(Y, Y_est)
        print("")
    
class Model2():
    # Model 2: Predict step3 from step1 using SVR and then predict step4 from step3 with free flight dynamics
    def __init__(self, step1, step3, step4, type):
        # Initial training
        self.name = "Model 2"
        self.type = type
        self.models13 = {}
        self.step1 = step1
        self.step3 = step3
        self.step4 = step4
        self._train_models(step1, step3)
        self.step1_columns = step1.columns
        self.step3_columns = step3.columns

        self.length_initial_data = len(self.step1)
        self.length_new_data = 0
    

    def _train_models(self, step1, step3):
        self.models13 = {}
        if self.type == "SVR":
            kernel = 'poly' # poly seems to work better for angle
            degree = 3
            for target in step3.columns:
                svr = SVR(kernel=kernel, degree=degree)
                svr.fit(step1, step3[target], sample_weight=None)
                self.models13[target] = svr
        elif self.type == "KNN":
            for target in step3.columns:
                # Create and train KNN regressor
                knn = KNeighborsRegressor(n_neighbors=10)
                knn.fit(step1, step3[target])
                self.models13[target] = knn
        elif self.type == "GPR":
            # Define kernel for GPR
            kernel = C(1.0, (1e-2, 1e2)) * RBF(1.0, (1e-2, 1e2))
            for target in step3.columns:
                gpr = GaussianProcessRegressor(kernel=kernel, n_restarts_optimizer=10)
                gpr.fit(step1, step3[target])
                self.models13[target] = gpr
        elif self.type == "RF":
            for target in step3.columns:
                rf = RandomForestRegressor(
                    n_estimators=100,  # Number of trees in the forest
                    max_depth=None,    # Maximum depth of the tree (None = full depth)
                    random_state=42,   # Ensures reproducibility
                    n_jobs=-1          # Use all available cores for training
                )
                rf.fit(step1, step3[target])
                self.models13[target] = rf

        elif self.type == "GBM":  # Add Gradient Boosting Regressor
            for target in step3.columns:
                gbm = GradientBoostingRegressor(
                    n_estimators=100,  # Number of boosting stages
                    learning_rate=0.1,  # Step size shrinkage
                    max_depth=3,  # Maximum depth of the individual regression estimators
                    random_state=42  # Ensures reproducibility
                )
                gbm.fit(step1, step3[target])
                self.models13[target] = gbm

    def retrain(self, df):
        self.step1 = df[['damping', 'pitch', 'speed', 'z_target', 'com_offset']]
        self.step3 = df[['q_o_x', 'q_o_z', 'q_o_theta', 'v_o_x', 'v_o_z', 'v_o_theta']]
        self.step4 = df[['x_land','theta_land']]

        # # Retrain the model
        # self._train_models(self.step1, self.step4)
        # Retrain the model
        self._train_models(self.step1, self.step3)


    def predict(self, step1, df_desired_pose=None):
        if self.type == "Delaunay":
            return df_desired_pose
        step3_predicted = pd.DataFrame()
        for target in self.models13.keys():
            step3_predicted[target] = self.models13[target].predict(step1)

        step4_predicted = _compute_landing_state(step3=step3_predicted)
        return step4_predicted   
    
    def inverse_predict(self, step4_target, df=None, dict_prev=None, bool_transfer=False, i_iter=None, df_iter=None):
        if self.type == "Delaunay":
            return self._inverse_predict_delaunay(step4_target, df, dict_prev, bool_transfer, i_iter, df_iter)
        else:
            # Define the loss function
            def loss_function(step1_values):
                # Convert the step1_values array into a DataFrame with appropriate columns
                step1_df = pd.DataFrame([step1_values], columns=self.step1_columns)

                # Predict step4 using the current step1_values
                step4_predicted = self.predict(step1_df)
                error_x = np.linalg.norm((step4_predicted['x_land'] - step4_target['x_land'])/Config.sigma_x)
                error_theta = np.linalg.norm((step4_predicted['theta_land'] - step4_target['theta_land'])/Config.sigma_theta)
                
                return error_x + error_theta

            # Run optimization
            result = minimize(
                loss_function,
                x0=Config.initial_guess,
                method='Nelder-Mead',
                bounds=Config.bounds,  # Adjust bounds as needed
                options={'disp': False}  # Disable verbose output
            )


            # Check if optimization was successful
            if not result.success:
                raise ValueError(f"Optimization failed: {result.message}")

            # Convert the optimized step1_values back into a DataFrame
            step1_predicted = pd.DataFrame([result.x], columns=self.step1_columns)
            return step1_predicted
    
    def _inverse_predict_delaunay(self, target, df, dict_prev=None, bool_transfer=False, i_iter=None, df_iter=None):
        target_threshold_rad = np.array([0.05, 0.25*np.pi]) 
        poses_rad = df[['x_land', 'theta_land']].values
        poses_rad[:, 1] = poses_rad[:, 1] * np.pi / 180        
        commands = df[['damping', 'pitch', 'speed']].values
        desired_pose_rad = np.zeros(2)
        desired_pose_rad[0] = target['x_land']
        desired_pose_rad[1] = target['theta_land'] * np.pi / 180
        delta = poses_rad - desired_pose_rad
        delta = delta / target_threshold_rad
        distances =  np.linalg.norm(delta, axis=1)

        #############################################################
        nearest_indices = np.argsort(distances)
        nearest_commands = commands[nearest_indices][:3]
        nearest_poses = poses_rad[nearest_indices][:3]
        nearest_deltas = delta[nearest_indices][:3]

        print("NEAR DELTAs: ", nearest_deltas)
        print("NEAR DISTANCES: ", distances[nearest_indices])

        print("THE NEAREST COMMAND: ", nearest_commands[0])
        print("THE NEAREST POSE: ", nearest_poses[0][0], nearest_poses[0][1]*180/np.pi)

        ######################## transfer learning ########################
        print("Iteration: ", i_iter)
        if bool_transfer and i_iter == 0:
            # First iteration, return the closest point directly
            print("First iteration, return the closest point directly, to get offset ")
            df_experiment_param = pd.DataFrame([[nearest_commands[0,0], nearest_commands[0,1], nearest_commands[0,2], 0.0, 0.12]], columns=self.step1_columns)
            cur_neighbors = {'nearest_commands': nearest_commands, 'nearest_poses': nearest_poses}
            return df_experiment_param, cur_neighbors
        
        if bool_transfer :
            # Second iteration, locate the 3 closest points and get the delta direction
            print("First iteration, use support set to get delta direction")
            df_iter_processed = df_iter.groupby(['damping','pitch', 'speed']).mean().reset_index()
            # get the command in df_iter
            # transfer_first_command = df_iter_processed[['damping', 'pitch', 'speed']].values
            # transfer_first_pose_deg = df_iter_processed[['x_land', 'theta_land']].values
            # transfer_first_pose_rad = np.zeros_like(transfer_first_pose_deg)
            # transfer_first_pose_rad[:, 0] = transfer_first_pose_deg[:, 0]
            # transfer_first_pose_rad[:, 1] = transfer_first_pose_deg[:, 1] * np.pi / 180
            # transfer_first_delta = transfer_first_pose_rad - desired_pose_rad
            # transfer_first_delta_normalized = transfer_first_delta / target_threshold_rad
            # transfer_first_distance = np.linalg.norm(transfer_first_delta_normalized)

            # new_nearest_commands = np.zeros((3, 3))
            # new_nearest_poses = np.zeros((3, 2))
            # new_nearest_deltas = np.zeros((3, 2))
            # new_distances = np.zeros(3)

            # put the first command
            # nearest_commands[0] = transfer_first_command
            # nearest_poses[0] = transfer_first_pose_deg
            # nearest_deltas[0] = transfer_first_delta
            # distances[0] = transfer_first_distance

            df_nearest_indices = np.argsort(distances)
            df_nearest_commands = commands[df_nearest_indices]
            df_nearest_poses = poses_rad[df_nearest_indices]
            df_nearest_deltas = delta[df_nearest_indices]
            df_distances = distances[df_nearest_indices]   
            print(df_nearest_commands)
            print(df_nearest_poses)
            print(df_nearest_deltas)
            print(df_distances)
            if i_iter == 1:
                nearest_commands[[1,2]] = df_nearest_commands[[1,2]]
                nearest_poses[[1, 2]] = df_nearest_poses[[1,2]]
                nearest_deltas[[1, 2]] = df_nearest_deltas[[1,2]]
                distances[[1, 2]] = df_distances[[1,2]]
            elif i_iter == 2:
                nearest_commands[[1,2]] = df_nearest_commands[[1,3]]
                nearest_poses[[1, 2]] = df_nearest_poses[[1,3]]
                nearest_deltas[[1, 2]] = df_nearest_deltas[[1,3]]
                distances[[1, 2]] = df_distances[[1,3]]
            else: # start to use df_iter
                # poses_rad = df[['x_land', 'theta_land']].values
                # poses_rad[:, 1] = poses_rad[:, 1] * np.pi / 180        
                # commands = df[['damping', 'pitch', 'speed']].values
                # desired_pose_rad = np.zeros(2)
                # desired_pose_rad[0] = target['x_land']
                # desired_pose_rad[1] = target['theta_land'] * np.pi / 180
                # delta = poses_rad - desired_pose_rad
                # delta = delta / target_threshold_rad
                # distances =  np.linalg.norm(delta, axis=1)
                iter_poses_rad = df_iter_processed[['x_land', 'theta_land']].values
                iter_poses_rad[:, 1] = iter_poses_rad[:, 1] * np.pi / 180
                iter_commands = df_iter_processed[['damping', 'pitch', 'speed']].values
                iter_delta = iter_poses_rad - desired_pose_rad
                iter_delta = iter_delta / target_threshold_rad
                iter_distances = np.linalg.norm(iter_delta, axis=1)
                
                iter_nearest_indices = np.argsort(iter_distances)[:3]
                nearest_commands = iter_commands[iter_nearest_indices]
                nearest_poses = iter_poses_rad[iter_nearest_indices]
                nearest_deltas = iter_delta[iter_nearest_indices]
                distances = iter_distances[iter_nearest_indices]
        ######################## transfer learning ########################
        print("NEAR DELTAs: ", nearest_deltas)
        print("NEAR DISTANCES: ", distances)

        print("THE NEAREST COMMAND: ", nearest_commands[0])
        print("THE NEAREST POSE: ", nearest_poses[0][0], nearest_poses[0][1]*180/np.pi)

        selected_near_commands = np.zeros_like(nearest_commands)
        selected_near_poses = np.zeros_like(nearest_poses)
        selected_near_deltas = np.zeros_like(nearest_deltas)
        selected_distances = np.zeros_like(distances[:3])

        if (dict_prev is not None and not bool_transfer) or (bool_transfer and i_iter > 3):
            # previous iteration
            prev_nearest_commands = dict_prev['nearest_commands']
            prev_nearest_poses = dict_prev['nearest_poses']
            prev_trial_command = dict_prev['trial_command']
            prev_trial_pose = dict_prev['trial_pose']

            prev_deltas_normalized = (prev_nearest_poses - prev_trial_pose) / target_threshold_rad
            prev_distances = np.linalg.norm(prev_deltas_normalized, axis=1)

            prev_tral_delta_normalized = (prev_trial_pose - desired_pose_rad) / target_threshold_rad
            prev_trial_distance = np.linalg.norm(prev_tral_delta_normalized)

            if prev_trial_distance - prev_distances[2] > -0.2:
                print("Not making progress, change the support set...")
                # selected_near_commands[:1] = nearest_commands[:1]
                # selected_near_poses[:1] = nearest_poses[:1]
                # selected_near_deltas[:1] = nearest_deltas[:1]
                # selected_distances[:1] = distances[:1]
                sorted_distance = np.argsort(distances)
                df_size = len(df)

                # # put the second nearest command
                # for i in np.arange(1, df_size):
                #     tmp_command = commands[sorted_distance[i]]
                #     if np.isclose(tmp_command, prev_trial_command).all():
                #         continue
                #     else:
                #         selected_near_commands[1] = tmp_command
                #         selected_near_poses[1] = poses_rad[sorted_distance[i]]
                #         selected_near_deltas[1] = delta[sorted_distance[i]]
                #         selected_distances[1] = distances[sorted_distance[i]]
                #         break
                selected_near_commands[:2] = prev_nearest_commands[:2]
                selected_near_poses[:2] = prev_nearest_poses[:2]
                # selected_near_deltas[:2] = prev_nearest_poses[:2]
                # put the third nearest command
                for i in np.arange(1, df_size):
                    tmp_command = commands[sorted_distance[i]]
                    command_ranges = [1.2, 0.6, 0.3]
                    command_diff_normalized = (tmp_command - prev_trial_command) / command_ranges
                    command_diff_normalized1 = (tmp_command - prev_nearest_commands[1]) / command_ranges
                    command_diff_normalized2 = (tmp_command - prev_nearest_commands[2]) / command_ranges
                    if np.linalg.norm(command_diff_normalized, ord=np.inf) > 0.3 \
                        and np.linalg.norm(command_diff_normalized1, ord=np.inf) > 0.3 \
                        and np.linalg.norm(command_diff_normalized2, ord=np.inf) > 0.3:
                        selected_near_commands[2] = tmp_command
                        selected_near_poses[2] = poses_rad[sorted_distance[i]]
                        selected_near_deltas[2] = delta[sorted_distance[i]]
                        selected_distances[2] = distances[sorted_distance[i]]
                        break
                print("Previous commands: ", prev_nearest_commands)
                print("Previous poses: ", prev_nearest_poses)
                print("Previous distance: ", prev_distances)
                print("Previous trial command: ", prev_trial_command)
                print("Previous trial pose: ", prev_trial_pose)
                print("Previous trial distance: ", prev_trial_distance)
                print("################################################")
                print("Selected commands: ", selected_near_commands)
                print("Selected poses: ", selected_near_poses)
                print("Selected errors: ", selected_near_deltas)

                # Update the quantities
                nearest_commands = selected_near_commands
                nearest_poses = selected_near_poses
                nearest_deltas = selected_near_deltas



        delta_commmand_1 = nearest_commands[1] - nearest_commands[0]
        delta_commmand_2 = nearest_commands[2] - nearest_commands[0]
        # delta_pose_1 = nearest_poses[1] - nearest_poses[0]
        # delta_pose_2 = nearest_poses[2] - nearest_poses[0]

        min_alpha = -0.5
        max_alpha = 0.5
        # Use mesh to generate the candidate commands
        alpha1 = np.linspace(min_alpha, max_alpha, 1000)
        alpha2 = np.linspace(min_alpha, max_alpha, 1000)
        mesh_alpha1, mesh_alpha2 = np.meshgrid(alpha1, alpha2)
        mesh_weights = np.c_[mesh_alpha1.ravel(), mesh_alpha2.ravel()]
        delta_commands = np.dot(mesh_weights, np.array([delta_commmand_1, delta_commmand_2]))

        # pred_delta_poses = np.dot(mesh_weights, np.array([delta_pose_1, delta_pose_2]))
        # pred_poses = pred_delta_poses + nearest_poses[0]
        new_commands = delta_commands + nearest_commands[0]

        min_damping = 0.2
        max_damping = 1.4
        min_pitch = 0.2-0.05
        max_pitch = 0.8+0.05
        min_speed = 0.85-0.05
        max_speed = 1.15+0.05

        # filter obtain the commands that are within the bounds, 0 - damping, 1 - pitch, 2 - speed
        feasible_indices = np.where((new_commands[:, 0] >= min_damping) & (new_commands[:, 0] <= max_damping) \
                                    & (new_commands[:, 1] >= min_pitch) & (new_commands[:, 1] <= max_pitch) \
                                    & (new_commands[:, 2] >= min_speed) & (new_commands[:, 2] <= max_speed))[0]

        mesh_weights = mesh_weights[feasible_indices]
        new_commands = new_commands[feasible_indices]
        
        # find the best command within feasible ones
        qos = np.zeros((3, 3))
        vos = np.zeros((3, 3))

        for i in range(3):
            cur_command = nearest_commands[i]

            # cur_means = df[(df['pitch'] == cur_command[0]) 
            #                             & (df['speed'] == cur_command[1]) 
            #                             & (df['damping'] == cur_command[2])]
            # use isclose to avoid floating point errors
            if bool_transfer and i_iter > 2:
                cur_idx = np.where(np.isclose(df_iter_processed[['damping', 'pitch', 'speed']].values, cur_command).all(axis=1))[0]
            else:
                cur_idx = np.where(np.isclose(df[['damping', 'pitch', 'speed']].values, cur_command).all(axis=1))[0]
            cur_idx = np.min(cur_idx) # in case there are multiple indices
            cur_means = df.iloc[cur_idx]  
            qos[i] = cur_means[['q_o_x', 'q_o_z', 'q_o_theta']].values
            vos[i] = cur_means[['v_o_x', 'v_o_z', 'v_o_theta']].values

        # convert to radians for qos and vos   
        qos[:, 2] = qos[:, 2] * np.pi / 180
        vos[:, 2] = vos[:, 2] * np.pi / 180

        # pred delta qos and vos
        pred_delta_qo_1 = qos[1] - qos[0]
        pred_delta_qo_2 = qos[2] - qos[0]
        pred_delta_vo_1 = vos[1] - vos[0]
        pred_delta_vo_2 = vos[2] - vos[0]

        pred_delta_qos = np.dot(mesh_weights, np.array([pred_delta_qo_1, pred_delta_qo_2]))
        pred_delta_vos = np.dot(mesh_weights, np.array([pred_delta_vo_1, pred_delta_vo_2]))

        if not bool_transfer or (bool_transfer and i_iter > 2):
            predictions2_qos = pred_delta_qos + qos[0]
            predictions2_vos = pred_delta_vos + vos[0]
        elif i_iter == 1 or i_iter == 2:
            print("Still warm starting...")
            # get qos and vos from first iteration
            first_iter_qos = df_iter_processed.iloc[0][['q_o_x', 'q_o_z', 'q_o_theta']].values
            first_iter_vos = df_iter_processed.iloc[0][['v_o_x', 'v_o_z', 'v_o_theta']].values
            first_iter_qos = np.array(first_iter_qos).reshape(1, 3)
            first_iter_vos = np.array(first_iter_vos).reshape(1, 3)
            first_iter_qos[:, 2] = first_iter_qos[:, 2] * np.pi / 180
            first_iter_vos[:, 2] = first_iter_vos[:, 2] * np.pi / 180

            predictions2_qos = pred_delta_qos + first_iter_qos
            predictions2_vos = pred_delta_vos + first_iter_vos
            # cast to float64
            predictions2_qos = predictions2_qos.astype(np.float64)
            predictions2_vos = predictions2_vos.astype(np.float64)

        # predictions2_qos = np.dot(mesh_weights, qos)
        # predictions2_vos = np.dot(mesh_weights, vos)

        # use the projectile dynamics to compute the predicted poses
        delta_zs = predictions2_qos[:, 1]
        zdots = predictions2_vos[:, 1]
        sqrt_term = np.sqrt(zdots**2+2.0*9.81*delta_zs)
        flying_times = (zdots + sqrt_term) / 9.81

        landing_xs = predictions2_qos[:, 0] + predictions2_vos[:, 0] * flying_times
        landing_angles = predictions2_qos[:, 2] + predictions2_vos[:, 2] * flying_times

        predictions2_landing_poses_rad = np.c_[landing_xs, landing_angles]
        predictions2_landing_poses_deg = np.zeros_like(predictions2_landing_poses_rad)
        predictions2_landing_poses_deg[:, 0] = predictions2_landing_poses_rad[:, 0]
        predictions2_landing_poses_deg[:, 1] = predictions2_landing_poses_rad[:, 1] * 180 / np.pi

        desired_pose_deg = target.values.squeeze()
        desired_pose_rad = np.zeros_like(desired_pose_deg)
        desired_pose_rad[0] = desired_pose_deg[0]
        desired_pose_rad[1] = desired_pose_deg[1] * np.pi / 180
        errors2 = predictions2_landing_poses_rad - desired_pose_rad
        errors2_normalized = errors2 / target_threshold_rad
        # Extract the commands that close to the desired pose
        # extract the commands that have the smallest error
        min_error_idx = np.argmin(np.linalg.norm(errors2_normalized, axis=1))
        min_error = np.linalg.norm(errors2[min_error_idx])
        print("Min error: ", errors2[min_error_idx][0], errors2[min_error_idx][1]*180/np.pi)
        print("nearest commands: ", nearest_commands)
        print("Predicted command: ", new_commands[min_error_idx])
        print("Predicted pose: ", predictions2_landing_poses_deg[min_error_idx][0], predictions2_landing_poses_deg[min_error_idx][1])
        new_command = new_commands[min_error_idx]

        df_experiment_param = pd.DataFrame([[new_command[0], new_command[1], new_command[2], 0.0, 0.12]], columns=self.step1_columns)
        cur_neighbors = {'nearest_commands': nearest_commands, 'nearest_poses': nearest_poses}
        return df_experiment_param, cur_neighbors
        #############################################################
        
        
        pred_delta_poses = pred_delta_poses[feasible_indices]
        pred_poses = pred_poses[feasible_indices]

        predictions1_landing_poses_deg = np.zeros_like(pred_poses)
        predictions1_landing_poses_deg[:, 0] = pred_poses[:, 0]
        predictions1_landing_poses_deg[:, 1] = pred_poses[:, 1] * 180 / np.pi

        desired_pose_deg = target.values.squeeze()
        desired_pose_rad = np.zeros_like(desired_pose_deg)
        desired_pose_rad[0] = desired_pose_deg[0]
        desired_pose_rad[1] = desired_pose_deg[1] * np.pi / 180
        errors1 = pred_poses - desired_pose_rad
        errors1_normalized = errors1 / target_threshold_rad
        # Extract the commands that close to the desired pose
        # extract the commands that have the smallest error
        min_error_idx = np.argmin(np.linalg.norm(errors1_normalized, axis=1))
        min_error = np.linalg.norm(errors1_normalized[min_error_idx])
        print("Predicted min distance: ", min_error)
        print("Predicted error (Normalized): ", errors1_normalized[min_error_idx])
        print("Min error (deg): ", errors1[min_error_idx][0], errors1[min_error_idx][1]*180/np.pi)
        print("nearest commands: ", nearest_commands)
        print("nearest poses: ", nearest_poses)
        print("Predicted command: ", new_commands[min_error_idx])
        print("Predicted pose: ", predictions1_landing_poses_deg[min_error_idx][0], predictions1_landing_poses_deg[min_error_idx][1])
        new_command = new_commands[min_error_idx]

        df_experiment_param = pd.DataFrame([[new_command[0], new_command[1], new_command[2], 0.0, 0.12]], columns=self.step1_columns)
        cur_neighbors = {'nearest_commands': nearest_commands, 'nearest_poses': nearest_poses}
        return df_experiment_param, cur_neighbors


        max_trials = 10
        for trial in range(max_trials):
            # Find the 3 nearest neighbors
            nearest_indices = np.argsort(distances)[:3 + trial]
            nearest_commands = commands[nearest_indices]
            nearest_poses = poses_rad[nearest_indices]
            
            # Perform Delaunay triangulation
            delaunay_tri = Delaunay(nearest_poses)
            
            # Check if the desired pose is inside any of the triangles
            simplex = delaunay_tri.find_simplex(desired_pose_rad)
            if simplex >= 0:
                # Get the indices of the vertices of the triangle containing the desired pose
                triangle_indices = delaunay_tri.simplices[simplex]
                print("Found a valid triangle after", trial, "trials")
                return self._compute_delaunay_m2(delaunay_tri, target, nearest_commands[triangle_indices], simplex, nearest_poses[triangle_indices], df, dict_prev=dict_prev)


        print("Not found a valid triangle after", trial, "trials: outside the triangle")
        
        # If no valid triangle is found, use the 3 closest points for interpolation
        nearest_indices = np.argsort(distances)[:3]
        nearest_commands = commands[nearest_indices]
        nearest_poses = poses_rad[nearest_indices]
        
        # Perform Delaunay triangulation on these 3 closest points to use for extrapolation
        delaunay_tri = Delaunay(nearest_poses)
        simplex = 0  # Since we know we have only one triangle now
        return self._compute_delaunay_m2(delaunay_tri, target, nearest_commands, simplex, nearest_poses, df, dict_prev)
    
    def _compute_delaunay_m2(self, delaunay_tri, target, nearest_commands, simplex, nearest_poses, df, dict_prev=None):
        st = time.time()
        target_threshold_rad = np.array([0.05, 0.25*np.pi]) 
        # prepare alpha mesh
        min_alpha = -0.5
        max_alpha = 1.5
        # Use mesh to generate the candidate commands
        alpha1 = np.linspace(min_alpha, max_alpha, 1000)
        alpha2 = np.linspace(min_alpha, max_alpha, 1000)
        mesh_alpha1, mesh_alpha2 = np.meshgrid(alpha1, alpha2)
        mesh_alpha3 = 1 - mesh_alpha1 - mesh_alpha2
        mesh_weights = np.c_[mesh_alpha1.ravel(), mesh_alpha2.ravel(), mesh_alpha3.ravel()]
        # filter out weights with negative values
        mesh_weights = mesh_weights[(mesh_weights >= min_alpha).all(axis=1)]
        mesh_weights = mesh_weights[(mesh_weights <= max_alpha).all(axis=1)]

        new_commands = np.dot(mesh_weights, nearest_commands)
        min_damping = 0.2
        max_damping = 1.4
        min_pitch = 0.2-0.05
        max_pitch = 0.8+0.05
        min_speed = 0.85-0.05
        max_speed = 1.15+0.05

        # filter obtain the commands that are within the bounds, 0 - damping, 1 - pitch, 2 - speed
        feasible_indices = np.where((new_commands[:, 0] >= min_damping) & (new_commands[:, 0] <= max_damping) \
                                    & (new_commands[:, 1] >= min_pitch) & (new_commands[:, 1] <= max_pitch) \
                                    & (new_commands[:, 2] >= min_speed) & (new_commands[:, 2] <= max_speed))[0]

        mesh_weights = mesh_weights[feasible_indices]
        new_commands = new_commands[feasible_indices]


        if dict_prev is not None:
            # additional filter to avoid the same command as the previous trial
            # previous iteration
            prev_nearest_commands = dict_prev['nearest_commands']
            prev_nearest_poses = dict_prev['nearest_poses']
            prev_trial_command = dict_prev['trial_command']
            prev_trial_pose = dict_prev['trial_pose']
            # conditions to consider:
            # 1. if the prev_trial_pose is closer to the target than the nearest_poses 
            #    --> making progress, continue (with the same pitch direction)
            # 2. if the prev_trial_pose is further from the target than the nearest_poses 
            #    --> not making progress, same set of nearest_poses
            #    --> change the pitch direction: compare the prev_trial_command with the nearest_commands
            
            # if the nearest_commands are the same as the prev_nearset_commands, then change the pitch direction
            if np.isclose(nearest_commands, prev_nearest_commands).all():
                # get the previous pitch direction
                prev_distances = np.linalg.norm(prev_nearest_poses - prev_trial_pose, axis=1)
                prev_closest_idx = np.argmin(prev_distances)
                prev_closest_pitch = prev_nearest_commands[prev_closest_idx][1]
                prev_trial_pitch = prev_trial_command[1]
                if np.isclose(prev_closest_pitch, prev_trial_pitch):
                    # force to explore the other pitch direction
                    valid_indices = np.where((new_commands[:, 1] > prev_trial_pitch+0.1) or (new_commands[:, 1] < prev_trial_pitch-0.1))[0]
                    mesh_weights = mesh_weights[valid_indices]
                    new_commands = new_commands[valid_indices]
                elif prev_closest_pitch < prev_trial_pitch:
                    # force to explore the smaller pitch direction
                    valid_indices = np.where(new_commands[:, 1] < prev_closest_pitch)[0]
                    mesh_weights = mesh_weights[valid_indices]
                    new_commands = new_commands[valid_indices]
                else:
                    # force to explore the larger pitch direction
                    valid_indices = np.where(new_commands[:, 1] > prev_closest_pitch)[0]
                    mesh_weights = mesh_weights[valid_indices]
                    new_commands = new_commands[valid_indices]

        # find the best command within feasible ones
        qos = np.zeros((3, 3))
        vos = np.zeros((3, 3))

        for i in range(3):
            cur_command = nearest_commands[i]

            # cur_means = df[(df['pitch'] == cur_command[0]) 
            #                             & (df['speed'] == cur_command[1]) 
            #                             & (df['damping'] == cur_command[2])]
            # use isclose to avoid floating point errors
            cur_idx = np.where(np.isclose(df[['damping', 'pitch', 'speed']].values, cur_command).all(axis=1))[0]
            cur_idx = np.min(cur_idx) # in case there are multiple indices
            cur_means = df.iloc[cur_idx]  
            qos[i] = cur_means[['q_o_x', 'q_o_z', 'q_o_theta']].values
            vos[i] = cur_means[['v_o_x', 'v_o_z', 'v_o_theta']].values

        # convert to radians for qos and vos   
        qos[:, 2] = qos[:, 2] * np.pi / 180
        vos[:, 2] = vos[:, 2] * np.pi / 180

        predictions2_qos = np.dot(mesh_weights, qos)
        predictions2_vos = np.dot(mesh_weights, vos)

        # use the projectile dynamics to compute the predicted poses
        delta_zs = predictions2_qos[:, 1]
        zdots = predictions2_vos[:, 1]
        sqrt_term = np.sqrt(zdots**2+2.0*9.81*delta_zs)
        flying_times = (zdots + sqrt_term) / 9.81

        landing_xs = predictions2_qos[:, 0] + predictions2_vos[:, 0] * flying_times
        landing_angles = predictions2_qos[:, 2] + predictions2_vos[:, 2] * flying_times

        predictions2_landing_poses_rad = np.c_[landing_xs, landing_angles]
        predictions2_landing_poses_deg = np.zeros_like(predictions2_landing_poses_rad)
        predictions2_landing_poses_deg[:, 0] = predictions2_landing_poses_rad[:, 0]
        predictions2_landing_poses_deg[:, 1] = predictions2_landing_poses_rad[:, 1] * 180 / np.pi

        desired_pose_deg = target.values.squeeze()
        desired_pose_rad = np.zeros_like(desired_pose_deg)
        desired_pose_rad[0] = desired_pose_deg[0]
        desired_pose_rad[1] = desired_pose_deg[1] * np.pi / 180
        errors2 = predictions2_landing_poses_rad - desired_pose_rad
        errors2_normalized = errors2 / target_threshold_rad
        # Extract the commands that close to the desired pose
        # extract the commands that have the smallest error
        min_error_idx = np.argmin(np.linalg.norm(errors2_normalized, axis=1))
        min_error = np.linalg.norm(errors2[min_error_idx])
        print("Solving time: ", time.time() - st)
        print("Min error: ", errors2[min_error_idx][0], errors2[min_error_idx][1]*180/np.pi)
        print("nearest commands: ", nearest_commands)
        print("Predicted command: ", new_commands[min_error_idx])
        print("Predicted pose: ", predictions2_landing_poses_deg[min_error_idx][0], predictions2_landing_poses_deg[min_error_idx][1])
        new_command = new_commands[min_error_idx]

        df_experiment_param = pd.DataFrame([[new_command[0], new_command[1], new_command[2], 0.0, 0.12]], columns=self.step1_columns)
        cur_neighbors = {'nearest_commands': nearest_commands, 'nearest_poses': nearest_poses}
        return df_experiment_param, cur_neighbors

        
    def _compute_delaunay(self,delaunay_tri, target, nearest_commands, simplex, nearest_poses):


        transform = delaunay_tri.transform[simplex, :2]
        delta = target.values - delaunay_tri.transform[simplex, 2]

        b = np.dot(transform, delta.T)
        barycentric_coords = np.concatenate([np.squeeze(b), [1 - b.sum()]])
        
        # Compute the new command using barycentric interpolation
        new_command = np.dot(barycentric_coords, nearest_commands)
        new_command = np.squeeze(new_command)
        # experiment param
        df_experiment_param = pd.DataFrame([[new_command[0], new_command[1], new_command[2], 0.0, 0.12]], columns=self.step1_columns)
        return df_experiment_param

    
    def results(self, title, plot = True, print_result=True, margin=None, test_set = None, delaunay_pose=None, desired_pose=None):
        

        if test_set is not None:
            X = test_set[['damping', 'pitch', 'speed', 'z_target', 'com_offset']]
            Y = test_set[['x_land', 'theta_land']]
        else:
            X = self.step1
            Y = self.step4

        if self.type == "Delaunay":
            Y_est = Y
        else:
            Y_est = self.predict(X)

        print("")
        print(title + " results: ")
        if plot:
            _plot_target_state(title, margin, X, Y_est, delaunay_pose, desired_pose)
        if print_result: 
            _print_results(Y, Y_est)
        print("")

class Model3():
    # Model 3: Predict step2 from step1 using SVR, then predict step3 from step2 with friction model
    # and finally predict step4 from step3 with free flight dynamics
    def __init__(self, step1, step2, step4, omega_coef, velocity_coef):
        # Initial training
        self.name = "Model 3"
        self.svr_models12 = {}
        self.step1 = step1
        self.step2 = step2
        self.step4 = step4
        self._train_models(step1, step2)
        self.step1_columns = step1.columns
        self.step2_columns = step2.columns

        self.length_initial_data = len(self.step1)
        self.length_new_data = 0

        self.omega_coef = omega_coef
        self.velocity_coef = velocity_coef
    
    def _train_models(self, step1, step2):
        self.svr_models12 = {}
        kernel = 'poly' # poly seems to work better for angle
        degree = 3
        for target in step2.columns:
            svr = SVR(kernel=kernel, degree=degree)
            svr.fit(step1, step2[target])
            self.svr_models12[target] = svr

    def update(self, new_step1, new_step2, weight_factor=2):
        # Combine old and new data
        combined_step1 = pd.concat([self.step1, new_step1], ignore_index=True)
        combined_step2 = pd.concat([self.step2, new_step2], ignore_index=True)
        
        # Create sample weights
        old_weight = 1
        new_weight = weight_factor
        self.length_new_data  += 1
        sample_weights = [old_weight] * self.length_initial_data + [new_weight] * self.length_new_data

        # Retrain the model
        self._train_models(combined_step1, combined_step2)
        
        # Update internal data
        self.step1 = combined_step1
        self.step2 = combined_step2

    def predict(self, step1):
        step2_predicted = pd.DataFrame()
        for target in self.svr_models12.keys():
            step2_predicted[target] = self.svr_models12[target].predict(step1)

        step3_predicted = _compute_release_state(step1=step1, step2=step2_predicted, omega_coef=self.omega_coef, velocity_coef=self.velocity_coef)
        step4_predicted = _compute_landing_state(step3=step3_predicted)
        
        return step4_predicted   
    
    def inverse_predict(self, step4_target):
        # Define the loss function
        def loss_function(step1_values):
            # Convert the step1_values array into a DataFrame with appropriate columns
            step1_df = pd.DataFrame([step1_values], columns=self.step1_columns)

            # Predict step4 using the current step1_values
            step4_predicted = self.predict(step1_df)
            error_x = np.linalg.norm((step4_predicted['x_land'] - step4_target['x_land'])/Config.sigma_x)
            error_theta = np.linalg.norm((step4_predicted['theta_land'] - step4_target['theta_land'])/Config.sigma_theta)
            
            return error_x + error_theta

        # Run optimization
        result = minimize(
            loss_function,
            x0=Config.initial_guess,
            method='Nelder-Mead',
            bounds=Config.bounds,  # Adjust bounds as needed
            options={'disp': False}  # Disable verbose output
        )


        # Check if optimization was successful
        if not result.success:
            raise ValueError(f"Optimization failed: {result.message}")

        # Convert the optimized step1_values back into a DataFrame
        step1_predicted = pd.DataFrame([result.x], columns=self.step1_columns)
        return step1_predicted

    
    def results(self, title, plot = True, print_result=True, margin=None):
        prediction = self.predict(self.step1)
        print("")
        print(title + " results: ")
        if plot:
            _plot_target_state(title, margin, self.step1, prediction)
        if print_result: 
            _print_results(self.step4, prediction)
        print("")

class ModelAverage():
    # ModelAverage: Gives mean value of step234 for each unique step1
    def __init__(self, step1, step2, step3, step4):
        # Initial training
        self.name = "Model Average"
        self.step1_columns = step1.columns
        self.step2_columns = step2.columns
        self.step3_columns = step3.columns
        self.step4_columns = step4.columns

        self.step1 = step1
        self.step4 = step4

        # Combine step1 and step4 for grouping
        self.data = pd.concat([step1, step2, step3, step4], axis=1)

        # Group by step1 columns and calculate mean for step4
        self.grouped_data = self.data.groupby(step1.columns.tolist(), as_index=False).mean() 
        
        # Extract averages for each step
        self.step1_average = self.grouped_data[self.step1_columns]
        self.step2_average = self.grouped_data[self.step2_columns]
        self.step3_average = self.grouped_data[self.step3_columns]
        self.step4_average = self.grouped_data[self.step4_columns]

    def predict(self, step1):
        """
        For a given step1, return the averaged step4 values
        """
        # Merge input step1 with the grouped data to map averaged step4 values
        merged = pd.merge(step1, self.grouped_data, on=self.step1_columns.tolist(), how='left')

        # Extract the averaged step4 columns from the merged data
        step4_repeated = merged[self.step4_columns]
        return step4_repeated

    def results(self, title, plot = True, print_result=True, margin=None, df = None):
        if df is not None:
            Y = df[['x_land', 'theta_land']]
            X = df[['damping', 'pitch', 'speed', 'z_target', 'com_offset']]

            df_average = df.groupby(['damping','pitch', 'speed']).mean().reset_index()
            Y_est = X.merge(
                df_average[['damping', 'pitch', 'speed', 'z_target', 'com_offset', 'x_land', 'theta_land']],
                on=['damping', 'pitch', 'speed', 'z_target', 'com_offset'],
                how='left'
            )[['x_land', 'theta_land']]

        else:
            X = self.step1
            Y = self.step4
            Y_est = self.predict(X)

        print("")
        print(title + " results: ")
        if plot:
            _plot_target_state(title, margin, X, Y_est)
        if print_result: 
            _print_results(Y, Y_est)
        print("")

    

def _compute_release_state(step1, step2, omega_coef, velocity_coef):
    q_h_x = step2['q_h_x']
    q_h_z = step2['q_h_z']
    q_h_theta = step2['q_h_theta']
    v_h_x = step2['v_h_x']
    v_h_z = step2['v_h_z']
    v_h_theta = step2['v_h_theta']

    q_r_x = step2['q_r_x']
    q_r_z = step2['q_r_z']
    q_r_theta = step2['q_r_theta']
    v_r_x = step2['v_r_x']
    v_r_z = step2['v_r_z']
    v_r_theta = step2['v_r_theta']

    damping = step1['damping']


    q_o_x = q_h_x + q_r_x
    q_o_z = q_h_z + q_r_z
    q_o_theta = q_h_theta + q_r_theta

    if Config.method == TransferMethod.PERFECT_TRANSFERT:
        v_o_theta = v_h_theta + v_r_theta
        v_o_x = v_h_x + v_r_x
        v_o_z = v_h_z + v_r_z

    elif Config.method == TransferMethod.DAMPING:
        v_o_theta   = (v_h_theta + v_r_theta) * (1 + damping * omega_coef)
        v_o_x      = (v_h_x + v_r_x) * (1 + damping * velocity_coef)
        v_o_z      = (v_h_z + v_r_z) * (1 + damping * velocity_coef)


    # Create a pandas Series for the impact
    step3_predicted = pd.DataFrame({
        "q_o_x": q_o_x.flatten() if isinstance(q_o_x, np.ndarray) else q_o_x,
        "q_o_z": q_o_z.flatten() if isinstance(q_o_z, np.ndarray) else q_o_z,
        "q_o_theta": q_o_theta.flatten() if isinstance(q_o_theta, np.ndarray) else q_o_theta,
        "v_o_x": v_o_x.flatten() if isinstance(v_o_x, np.ndarray) else v_o_x,
        "v_o_z": v_o_z.flatten() if isinstance(v_o_z, np.ndarray) else v_o_z,
        "v_o_theta": v_o_theta.flatten() if isinstance(v_o_theta, np.ndarray) else v_o_theta,
    })

    return step3_predicted

def _compute_landing_state(step3, friction = 0.0):

    q_o_x  = step3['q_o_x']
    q_o_z  = step3['q_o_z']
    q_o_theta  = step3['q_o_theta']
    v_o_x  = step3['v_o_x']
    v_o_z  = step3['v_o_z']
    v_o_theta  = step3['v_o_theta']

    h = Config.target_height
    g = -9.81
    a = 0.5 * g
    b = v_o_z
    c = q_o_z - h


    # Calculate time of impact
    t_land = (-b - np.sqrt(b**2 - 4 * a * c)) / (2 * a)
    z_land = q_o_z + v_o_z * t_land + 0.5 * g * t_land**2 # This is equal to h but it can be used as verification
    if (np.abs(z_land - h) > 1e-12).any():
        print("Error landing estimation")
    x_land = q_o_x + v_o_x * t_land
    theta_land = q_o_theta + v_o_theta * t_land
    
    # Create a pandas Series for the impact
    step4_predicted = pd.DataFrame({
        "x_land": x_land.flatten() if isinstance(x_land, np.ndarray) else x_land,
        "theta_land": theta_land.flatten() if isinstance(theta_land, np.ndarray) else theta_land,
    })


    return step4_predicted

def _plot_target_state(title, margin, step1, step4, delaunay_pose=None, desired_pose=None):
    pitch=step1['pitch']
    speed=step1['speed']
    damping=step1['damping']
    com_offset=step1['com_offset']

    x_land=step4['x_land']
    theta_land=step4['theta_land']

    n = pitch.shape[0]

    # Define unique markers for each pitch value
    pitch_unique = np.unique(pitch)
    markers = ['o', 's', '^', 'D', 'v']  # Extend this list if more unique pitches exist
    pitch_marker_map = {val: markers[i % len(markers)] for i, val in enumerate(pitch_unique)}

    # Define fixed sizes for each unique speed in order
    speed_unique = np.unique(speed)
    # Define sizes between 100 and 400 based on the unique speed values
    sizes = 100 + 300 * (speed_unique - np.min(speed_unique)) / (np.max(speed_unique) - np.min(speed_unique))  
    speed_size_map = {val: sizes[i] for i, val in enumerate(sorted(speed_unique))}


    damping_unique = np.unique(damping)

    com_offset_unique = np.unique(com_offset)
    com_offset_style_map = {val: 'solid' if i == 0 else 'dashed' for i, val in enumerate(com_offset_unique)}

    # Plotting
    plt.figure(figsize=(12, 8))
    plt.suptitle(str(title), fontsize=16)
    plt.axhline(y=np.pi, color='black', linestyle='--')
    plt.axhline(y=np.pi*2.0, color='black', linestyle='--')
    for i in range(n):
        plt.scatter(x_land.iloc[i], theta_land.iloc[i]/180*np.pi,
                    color=plt.cm.viridis(damping.iloc[i] / max(damping)),  # Normalize damping for colormap
                    marker=pitch_marker_map[pitch.iloc[i]],
                    s=speed_size_map[speed.iloc[i]],  # Use fixed size based on speed
                    edgecolor='black', linestyle=com_offset_style_map[com_offset.iloc[i]], alpha=0.7)
        
    # Creating a legend
    # Compact the legend by creating a legend for unique combinations
    color_legend_elements = [
        Line2D([0], [0], marker='o', color='w', label=f'damping: {d}',
               markerfacecolor=plt.cm.viridis(d / max(damping)), markersize=10, markeredgecolor='black')
        for d in damping_unique
    ]

    marker_legend_elements = [
        Line2D([0], [0], marker=pitch_marker_map[p], color='w', label=f'pitch: {p}',
               markerfacecolor='gray', markersize=10, markeredgecolor='black')
        for p in pitch_unique
    ]
    
    size_legend_elements = [
        Line2D([0], [0], marker='o', color='w', label=f'speed: {s}',
               markerfacecolor='gray', markersize=np.power(s,3)*10,  markeredgecolor='black')
        for s in speed_unique
    ]

    # TODO correct legend for com_offset which is supposed to be dashed
    offset_legend_elements = [
        Line2D([0], [0], marker='o', color='w', label=f'com_offset: {val}',
               markerfacecolor='gray', markersize=10, linestyle=com_offset_style_map[val], markeredgecolor='black')
        for val in com_offset_unique
    ]

    if delaunay_pose is not None:
        plt.scatter(
            delaunay_pose[:,0], 
            delaunay_pose[:,1] / 180 * np.pi, 
            facecolor='none',  # No fill color
            edgecolor='red',   # Outline color
            s=750,  # Adjust size as needed
            linewidth=2,  # Thickness of the outline
            label='Delaunay Pose', 
            zorder=5  # Ensure it's above other points
        )
        
    if desired_pose is not None:
        plt.scatter(
            desired_pose['x_land'], 
            desired_pose['theta_land'] / 180 * np.pi, 
            color='blue', 
            s=200,  # Adjust size as needed
            marker='x',  # Use 'x' for the cross marker
            linewidths=2,  # Line width for the cross
            label='Delaunay Pose', 
            zorder=5  # Ensure it's above other points
        )

    plt.legend(handles=color_legend_elements + marker_legend_elements + size_legend_elements + offset_legend_elements, bbox_to_anchor=(0.88, 1), loc='upper left', borderaxespad=0.)
    plt.gca().xaxis.set_major_locator(MultipleLocator(0.05))
    # Labels and title
    plt.xlabel('Landing X (m)')
    plt.ylabel('Landing Angle (rad)')
    if margin == None:
        plt.xlim([1.0, 1.7])
        plt.ylim([1.5, 8.5])
    else:
        plt.xlim([margin[0], margin[1]])
        plt.ylim([margin[2], margin[3]])
    plt.title('Landing X and Landing Angle Visualization')
    plt.grid(True)
    
    plt.show(block=False)
    plt.pause(0.001)

def _print_results(step4, prediction):
    # Evaluate Model Performance (Standard Deviation of Residuals)
    step4 = step4.reset_index(drop=True)
    prediction = prediction.reset_index(drop=True)

    residuals_x_land = step4['x_land'] - prediction['x_land']
    residuals_theta_land = step4['theta_land'] - prediction['theta_land']

    error_x_land = np.average(residuals_x_land)
    std_x_land = np.std(residuals_x_land)
    error_theta_land = np.average(residuals_theta_land)
    std_theta_land = np.std(residuals_theta_land)

    print(f"X     error + std dev : {error_x_land:.3f} +- {std_x_land:.3f}")
    print(f"Theta error + std dev : {error_theta_land:.3f} +- {std_theta_land:.3f}")


def model_subset(df, subset, reversed=False):
    # Subset types: "VerticesOuterCube", "InnerCube", "EdgeOuterCube", "Full"
    if subset == "VerticesOuterCube" or subset == "Small" or subset == "SmallCenter":
        damping = [0.2, 1.4]
        speed = [0.85, 1.15]
        pitch = [0.2, 0.8]
    elif subset == "InnerCube":
        damping = [0.6, 1.0]
        speed = [0.95, 1.05]
        pitch = [0.4, 0.6]
    elif subset == "EdgeOuterCube":
        damping = [0.8]
        speed = [1.0]
        pitch = [0.5]
    elif subset == "Full":
        return df
    elif subset == 'Simplex':
        # 'damping', 'pitch', 'speed'
        vertex_commands = np.array([[0.2, 0.2, 0.85],
                                    [0.2, 0.8, 1.15], 
                                    [1.4, 0.8, 1.15], 
                                    [1.4, 0.2, 1.15]])
        # set filtered df to be empty
        filtered_df = pd.DataFrame(columns=df.columns)
        for i in range(len(vertex_commands)):
            cur_command = vertex_commands[i]
            cur_df = df[(df['damping'] == cur_command[0]) 
                        & (df['pitch'] == cur_command[1]) 
                        & (df['speed'] == cur_command[2])]
            filtered_df = pd.concat([filtered_df, cur_df])
        print(f"Total entries after selection: {len(filtered_df)}")
        return filtered_df
    
    else: 
        print("Not implemented yet, returns df")
        return df

    filtered_df = df[df['damping'].isin(damping)]
    filtered_df = filtered_df[filtered_df['pitch'].isin(pitch)]
    filtered_df = filtered_df[filtered_df['speed'].isin(speed)]

    if reversed:
        filtered_df = df[~df.index.isin(filtered_df.index)]

    if subset == "SmallCenter":
        # add center
        center = df[(df['damping'] == 0.8) & (df['pitch'] == 0.5) & (df['speed'] == 1.0)]
        filtered_df = pd.concat([filtered_df, center])

        

    print(f"Total entries before selection: {len(df)}")
    print(f"Total entries after selection: {len(filtered_df)}")

    return filtered_df





