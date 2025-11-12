import time
import numpy as np
import copy

from ruckig import InputParameter, OutputParameter, Result, Ruckig, Synchronization
from ruckig import Trajectory as traj

NB_JOINT = 6

class Ruckig_controller:
    def __init__(self, utils=None, verbose=False):
        self.verbose = verbose
        NB_JOINT = 6
        self.dt = 1e-3
        self.rck = Ruckig(NB_JOINT, self.dt)
        self.inp = InputParameter(NB_JOINT)
        self.out = OutputParameter(NB_JOINT)

        # NOTE: Same margin_ratio for pos, vel, acc, etc. Could be different 
        margin_ratio = 1
        # if utils is None:
        #     self.utils = None
        #     self.hard_max_position = np.array([3 * np.pi / 2, np.pi / 2 + 0.3, np.pi, 3 * np.pi / 2, np.pi / 2, 3 * np.pi / 2])
        #     self.hard_min_position = np.array([-3 * np.pi / 2, -np.pi / 2 - 0.3, -0.05, -3 * np.pi / 2, -np.pi / 2, -3 * np.pi / 2])
        #     self.max_position = margin_ratio * (self.hard_max_position - self.hard_min_position) + self.hard_min_position
        #     self.min_position = margin_ratio * (self.hard_min_position - self.hard_max_position) + self.hard_max_position 

            
        #     self.inp.max_velocity = margin_ratio  * np.array([10, 10, 10, 13.6, 13.6, 13.6])
        #     self.inp.max_acceleration = margin_ratio  * np.array([40, 40, 40, 40, 40, 40])     
        #     self.inp.max_jerk = margin_ratio  * np.array([1500, 1500, 1500, 1500, 1500, 1500])  

        # else:
        self.utils = utils
        self.hard_max_position = utils.max_position
        self.hard_min_position = utils.min_position
        self.max_position = (self.hard_max_position - self.hard_min_position) + self.hard_min_position
        self.min_position = (self.hard_min_position - self.hard_max_position) + self.hard_max_position 
        self.inp.max_velocity = utils.max_velocity
        self.inp.max_acceleration = utils.max_acceleration
        self.inp.max_jerk = utils.max_jerk


        self.joint_traj_ruckig = traj(NB_JOINT)
        self.time_init_traj_joint = time.time_ns() / 10**9   

        self.freq = 1/self.dt
        
    def update_param_max_val(self):
        self.inp.max_velocity = self.utils.max_velocity
        self.inp.max_acceleration = self.utils.max_acceleration
        self.inp.max_jerk = self.utils.max_jerk
        print("self.inp.max_velocity: ", self.inp.max_velocity)
        print("self.inp.max_acceleration: ", self.inp.max_acceleration)
        print("self.inp.max_jerk: ", self.inp.max_jerk)
        

    def generate_trajectory(self, current_pose, current_velocity, target_pose, target_velocity, current_acceleration = [0.0] * NB_JOINT, target_acceleration = [0.0] * NB_JOINT):
        self.inp.current_position = current_pose
        self.inp.current_velocity = current_velocity
        self.inp.current_acceleration = current_acceleration
        self.inp.target_position = target_pose
        self.inp.target_velocity = target_velocity
        self.inp.target_acceleration = target_acceleration

        result = self.rck.calculate(self.inp, self.joint_traj_ruckig)
        if result == Result.ErrorInvalidInput:
            raise ValueError('Invalid input provided to trajectory generator.')

        self.time_init_traj = self._now()
        if self.verbose:
            print(f'Joint trajectory duration: {self.joint_traj_ruckig.duration:0.4f} [s] \n')
        return self.joint_traj_ruckig.duration

    def get_trajectory(self, time_from_start = None):
        if time_from_start is None:
            time_from_start = self._now() - self.time_init_traj
        if time_from_start > self.joint_traj_ruckig.duration:
            position, velocity, acceleration = self.joint_traj_ruckig.at_time(self.joint_traj_ruckig.duration)
        else:
            position, velocity, acceleration = self.joint_traj_ruckig.at_time(time_from_start)
        return position, velocity, acceleration
    
    def get_full_trajectory(self, joint_names, stamp):
        from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
        from std_msgs.msg import Header
        from builtin_interfaces.msg import Duration

        trajectory_msg = JointTrajectory()
        trajectory_msg.joint_names = joint_names
        trajectory_msg.header = Header()
        trajectory_msg.header.stamp = stamp  # Or rclpy.clock.Clock().now().to_msg()

        t = 0.0
        while t <= self.joint_traj_ruckig.duration:
            pos, vel, acc = self.joint_traj_ruckig.at_time(t)
            point = JointTrajectoryPoint()
            point.positions = pos
            point.velocities = vel
            point.accelerations = acc
            point.time_from_start = Duration(sec=int(t), nanosec=int((t - int(t)) * 1e9))
            trajectory_msg.points.append(point)
            t += self.dt

        # Final point at end
        pos, vel, acc = self.joint_traj_ruckig.at_time(self.joint_traj_ruckig.duration)
        final_point = JointTrajectoryPoint()
        final_point.positions = pos
        final_point.velocities = vel
        final_point.accelerations = acc
        final_point.time_from_start = Duration(
            sec=int(self.joint_traj_ruckig.duration),
            nanosec=int((self.joint_traj_ruckig.duration - int(self.joint_traj_ruckig.duration)) * 1e9)
        )
        trajectory_msg.points.append(final_point)

        return trajectory_msg
    
    def get_point_trajectory(self, joint_names, stamp):
        from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
        from std_msgs.msg import Header
        from builtin_interfaces.msg import Duration

        trajectory_msg = JointTrajectory()
        trajectory_msg.joint_names = joint_names
        trajectory_msg.header = Header()
        trajectory_msg.header.stamp = stamp

        t = time.time() + self.dt
        pos, vel, acc = self.joint_traj_ruckig.at_time(t)
        point = JointTrajectoryPoint()
        point.positions = pos
        point.velocities = vel
        point.accelerations = acc
        point.time_from_start = Duration(sec=int(t), nanosec=int((t - int(t)) * 1e9))
        trajectory_msg.points.append(point)
        return trajectory_msg

    def is_trajectory_finished(self, stability_time = 1):
        return self._now() - self.time_init_traj > self.joint_traj_ruckig.duration + stability_time
    
    def is_trajectory_valid(self):
        t_list = np.linspace(0, self.joint_traj_ruckig.duration, int(self.joint_traj_ruckig.duration * self.freq + 1))
        for t in t_list:
            position, _, _ = self.joint_traj_ruckig.at_time(t)
            if np.any(position > self.max_position) or np.any(position < self.min_position):
                print("Trajectory is not valid: position out of bounds")
                return False

        return True

    def get_error(self, current_position, current_velocity):
        target_position, target_velocity, _ = self.get_trajectory()

        error_position = target_position - current_position
        error_velocity = target_velocity - current_velocity
        return error_position, error_velocity

    def _now(self):
        return time.time_ns() / 1e9



    # Below generates linear trajectories, not using Ruckig
    def generate_linear_trajectory(self, current_pose, distance = 20):
    # def generate_linear_trajectory(self, start_q, start_fk, end_fk, robot_utils):
        # Returns a function that gives the position at time t
        # for a linear Z trajectory from start to start + distance

        start_fk = self.utils.forward_kinematic(current_pose)
        end_fk = copy.deepcopy(start_fk)
        end_fk[1][2] += distance

        # distance = np.linalg.norm(np.array(start_fk[1]) - np.array(end_fk[1]))
        velocity = 0.5  # n seconds for 10cm
        self.time_traj_linear = velocity * (distance / 0.1) 

        
        steps = int(self.time_traj_linear * self.freq)

        self.linear_traj = []
        self.linear_traj.append(current_pose)
        old_pos = current_pose
        time_init = time.time()
        for i in range(steps):
            new_fk = copy.deepcopy(start_fk)
            for j in range(3):
                new_fk[1][j] = start_fk[1][j] + (end_fk[1][j] - start_fk[1][j]) * i / steps
            new_pos = copy.deepcopy(self.utils.inverse_kinematics(end_fk[0], new_fk[1], old_pos))
            self.linear_traj.append(new_pos)
            old_pos = copy.deepcopy(new_pos)

        stability_time=1
        def position_at_time(t):
            if t > self.time_traj_linear + stability_time:
                return self.linear_traj[-1], [0.0] * NB_JOINT, [0.0] * NB_JOINT
            elif t > self.time_traj_linear:
                return self.linear_traj[-1], [0.0] * NB_JOINT, [0.0] * NB_JOINT
            else:
                return self.linear_traj[int(t * self.freq)], [0.0] * NB_JOINT, [0.0] * NB_JOINT
    
        self.linear_position_at_time = position_at_time

        self.time_init_traj_linear = self._now()
    
    def get_linear_trajectory(self):
        t = time.time_ns() / 10**9 - self.time_init_traj_linear
        
        position, velocity, acceleration = self.linear_position_at_time(t)
        return position, velocity, acceleration

    def is_linear_trajectory_finished(self, stability_time = 1):
        current_time = time.time_ns() / 10**9
        time_bool = current_time - self.time_init_traj_linear > self.time_traj_linear + stability_time


        # Using only time because due to the weight of the object there could be a small drift in the position
        if time_bool: # and dist_bool:
            return True
        else:
            return False
        
    