import numpy as np
import pinocchio as pin


class RobotUtils():

    def __init__(self, urdf_name="dynaarm_standalone.urdf", margin_position=0.9, margin_velocity=0.5, margin_acceleration=0.5, margin_torque=0.5, margin_jerk=0.5, verbose=False):
        self.verbose = verbose
        self.model_pin = pin.buildModelFromUrdf("/home/ros/ros2_ws/src/throw_flip_demo/description/" + urdf_name)
        self.data_pin = self.model_pin.createData()
        
        #self.frame_id = self.model_pin.getFrameId("wrist_rotation")
        self.frame_id = self.model_pin.getFrameId("robotiq_gripper_joint")

        # if margin_position == None:
        #     margin_position = 0.9
        # if margin_velocity == None:
        #     margin_velocity = 0.1
        # if margin_acceleration == None:
        #     margin_acceleration = 0.1
        # if margin_torque == None:
        #     margin_torque = 0.9
        # if margin_jerk == None:
        #     margin_jerk = 0.9

        # Robot parameters
        # hard_max_position = np.array([3 * np.pi / 2, np.pi / 2 + 0.3, np.pi, 3 * np.pi / 2, np.pi / 2, 3 * np.pi / 2])
        # hard_min_position = np.array([-3 * np.pi / 2, -np.pi / 2 - 0.3, -0.05, -3 * np.pi / 2, -np.pi / 2, -3 * np.pi / 2])
        
        # Second joint limited
        
        self.update_margins(margin_position, margin_velocity, margin_acceleration, margin_torque, margin_jerk)

        self.n = len(self.max_position)
        
    def update_margins(self, margin_position=0.9, margin_velocity=0.5, margin_acceleration=0.5, margin_torque=0.5, margin_jerk=0.5):
        hard_max_position = np.array([3 * np.pi / 2, np.pi / 2, np.pi, 3 * np.pi / 2, np.pi / 2, 3 * np.pi / 2])
        hard_min_position = np.array([-3 * np.pi / 2, -np.pi / 2, -0.05, -3 * np.pi / 2, -np.pi / 2, -3 * np.pi / 2])
        self.max_position = np.array(margin_position * (hard_max_position - hard_min_position) + hard_min_position)
        self.min_position = np.array(margin_position * (hard_min_position - hard_max_position) + hard_max_position)

        self.max_velocity = margin_velocity * np.array([10, 10, 10, 13.6, 13.6, 13.6])
        self.max_acceleration = margin_acceleration * np.array([40, 50, 40, 10, 10, 10])
        self.max_jerk = margin_jerk * np.array([1500, 1500, 1500, 1500, 1500, 1500])
        self.max_torque = margin_torque * np.array([80, 80, 80, 60, 60, 60]) # This could be increased to 120, ex: must be changed in the shoulder_flexion.yaml
        


    ## Compute random joint position and velocity inside bounds (with margin)
    # return: a tuple of joint position and velocity
    def sample_random_state(self):
        random_position = np.random.rand(self.n)*(self.max_position - self.min_position) + self.min_position
        random_velocity = np.random.rand(self.n)*(2*self.max_velocity) - self.max_velocity
        return random_position, random_velocity


    ## Check that joint position and velocity is inside bounds (with margin)
    # position: joint position to check
    # velocity: joint velocity to check
    # return: flag (0 is ok)
    def check_state_in_bounds(self, position, velocity, acceleration=None, jerk=None, torque=None):
        
        position_check = (position > self.max_position).any() or (position < self.min_position).any()
        velocity_check = (np.abs(velocity) > self.max_velocity).any()

        if acceleration is None:
            acceleration_check = False
        else:
            acceleration_check = (np.abs(acceleration) > self.max_acceleration).any()
        
        if jerk is None:
            jerk_check = False
        else:
            jerk_check = (np.abs(acceleration) > self.max_jerk).any()

        if torque is None:
            torque_check = False
        else:
            torque_check = (np.abs(torque) > self.max_torque).any()



        check_flag = True

        # Position outside bounds
        if (position_check ):
            position = np.array(position)
            position_bool = np.logical_or(position > self.max_position, position < self.min_position)
            time, joint = np.where(position_bool)
            time = time[0]
            joint = joint[0]
            if self.verbose:
                print("Position out of bounds for joint " + str(joint) + " : " + str(position[time, joint]) + " > " + str(self.max_position[joint]) + " or < " + str(self.min_position[joint]))
            
            check_flag =  False
        
        # Velocity outside bounds
        if (velocity_check):
            velocity = np.array(velocity)
            velocity_bool = np.array(np.abs(velocity) > (self.margin_velocity*self.max_velocity))
            time, joint = np.where(velocity_bool)
            time = time[0]
            joint = joint[0]
            if self.verbose:
                print("Velocity out of bounds for joint " + str(joint) + " : " + str(np.abs(velocity[time, joint])) + " > " + str(self.margin_velocity*self.max_velocity[joint]))
            
            check_flag =  False
        
        # Acceleration outside bounds
        if (acceleration_check):
            acceleration = np.array(acceleration)
            acceleration_bool = np.array(np.abs(acceleration) > (self.max_acceleration))
            time, joint = np.where(acceleration_bool)
            time = time[0]
            joint = joint[0]
            if self.verbose:
                print("Acceleration out of bounds for joint " + str(joint) + " : " + str(np.abs(acceleration[time, joint])) + " > " + str(self.max_acceleration[joint]))

            
            check_flag = False

        # Jerk outside bounds
        if (jerk_check):
            jerk = np.array(jerk)
            jerk_bool = np.array(np.abs(jerk) > (self.max_jerk))
            time, joint = np.where(jerk_bool)
            time = time[0]
            joint = joint[0]
            if self.verbose:
                print("Jerk out of bounds for joint " + str(joint) + " : " + str(np.abs(jerk[time, joint])) + " > " + str(self.max_jerk[joint]))
            check_flag = False

        if False: # (torque_check):
            torque = np.array(torque)
            torque_bool = np.array(np.abs(torque) > (self.max_torque))
            time, joint = np.where(torque_bool)
            time = time[0]
            joint = joint[0]
            if self.verbose:
                print("Torque out of bounds for joint " + str(joint) + " : " + str(np.abs(torque[time, joint])) + " > " + str(self.max_torque[joint]))

            check_flag = False

        # Torque outside bounds
        
        return check_flag


    ## Pinocchio basic inverse kinematic
    # R: desired rotation matrix
    # position: desired task space position
    # q0_init: initial guess, used to have a solution close to it
    # return: joint position
    def inverse_kinematics(self, R, position, q0_init = None):

        eps    = 1e-4
        IT_MAX = 1000
        DT     = 1e-1
        damp   = 1e-12

        if q0_init is None:
            q0, _ = self.sample_random_state()
        else:
            q0 = q0_init
                

        pin.forwardKinematics(self.model_pin ,self.data_pin , q0)
        pin.updateFramePlacement(self.model_pin, self.data_pin, self.frame_id)

        oMdes = pin.SE3.Identity()
        oMdes.rotation = R
        oMdes.translation = position
        
        i=0
        while True:
            pin.forwardKinematics(self.model_pin ,self.data_pin , q0)
            pin.updateFramePlacement(self.model_pin, self.data_pin, self.frame_id)
            dMi = oMdes.actInv(self.data_pin.oMf[self.frame_id])
            err = pin.log(dMi).vector
            if np.linalg.norm(err) < eps:
                success = True
                break
            if i >= IT_MAX:
                success = False
                print("Inverse kinematics did not converge")
                break
            J = pin.computeFrameJacobian(self.model_pin, self.data_pin, q0, self.frame_id)
            v = - J.T.dot(np.linalg.solve(J.dot(J.T) + damp * np.eye(6), err))
            q0 = pin.integrate(self.model_pin, q0, v*DT)
            # if not i % 100:
            #     print('%d: error = %s' % (i, err.T))
            i += 1

        return q0


    ## Damped pseudo-inverse inverse velocity (cartesian to joint)
    # q: joint configuration
    # linear_velocity: task space linear velocity (3D)
    # angular_velocity: task space angular velocity (3D)
    # return: joint velocity
    def inverse_velocity(self, q, linear_velocity, angular_velocity):
        # If angular velocity is None, we only constraint the linear velocity
        if angular_velocity is None:
            only_linear = True
            angular_velocity = np.zeros(3)
        else:
            only_linear = False

        task_velocity = np.concatenate( (linear_velocity, angular_velocity) )

        pin.forwardKinematics(self.model_pin ,self.data_pin , q)
        pin.updateFramePlacement(self.model_pin, self.data_pin, self.frame_id)
        J = pin.computeFrameJacobian(self.model_pin, self.data_pin, q, self.frame_id)


        R_tot = np.zeros((6,6))
        R_tot[0:3, 0:3] = self.data_pin.oMf[self.frame_id].rotation
        R_tot[3:, 3:] = self.data_pin.oMf[self.frame_id].rotation
        J = R_tot@J


        if not only_linear:
            J_damped = J@J.T + np.identity(6)*1e-5
            qdot = J.T@np.linalg.solve(J_damped, task_velocity)

        else:
            J_lin = J[0:3, :]
            J_damped = J_lin@J_lin.T + np.identity(3)*1e-5
            qdot = J_lin.T @ np.linalg.solve(J_damped, task_velocity[0:3])


        return qdot

    ## Simple conversion from joint to cartesian velocity
    # q: joint configuration
    # qdot: joint velocity
    # return: cartesian velocity (6D linear + angular)
    def forward_velocity(self, q, qdot):
        pin.forwardKinematics(self.model_pin ,self.data_pin , q, qdot)
        vel = pin.getFrameVelocity(self.model_pin, self.data_pin, self.frame_id, pin.LOCAL_WORLD_ALIGNED)

        return np.concatenate((vel.linear, vel.angular))
    
    def normal_jacobian(self, q):

        pin.forwardKinematics(self.model_pin ,self.data_pin , q)
        pin.updateFramePlacement(self.model_pin, self.data_pin, self.frame_id)
        J = pin.computeFrameJacobian(self.model_pin, self.data_pin, q, self.frame_id)

        R_tot = np.zeros((6,6))
        R_tot[0:3, 0:3] = self.data_pin.oMf[self.frame_id].rotation
        R_tot[3:, 3:] = self.data_pin.oMf[self.frame_id].rotation
        J = R_tot@J

        return J

    ## Simple forward kinematic
    # q: joint configuration
    # return: tuple of rotation matrix and task position vector of the end effector
    def forward_kinematic(self, q):

        pin.forwardKinematics(self.model_pin ,self.data_pin , q)
        pin.updateFramePlacement(self.model_pin, self.data_pin, self.frame_id)

        return self.data_pin.oMf[self.frame_id].rotation, np.around(self.data_pin.oMf[self.frame_id].translation, 4)
    
    def forward_classic_acc_world_aligned(self, q, qdot, qddot):
        pin.forwardKinematics(self.model_pin, self.data_pin, q, qdot, qddot)
        pin.updateFramePlacement(self.model_pin, self.data_pin, self.frame_id)
        frame_acc_aligned_classic = pin.getFrameClassicalAcceleration(self.model_pin, self.data_pin, self.frame_id, pin.ReferenceFrame.LOCAL_WORLD_ALIGNED)
        return frame_acc_aligned_classic
    

    def get_torque(self, q, qdot, qddot):
        tau = pin.rnea(self.model_pin, self.data_pin, q, qdot, qddot)
        return tau
