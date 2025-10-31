from launch import LaunchDescription
from launch_ros.actions import Node
# from launch.actions import DeclareLaunchArgument, ExecuteProcess
# from launch.substitutions import LaunchConfiguration
# import datetime

def generate_launch_description():
    # Example for how to dynamically generate a timestamp for logging (if needed)
    # log_time = datetime.datetime.now().strftime("%Y-%m-%d-%H-%M-%S")

    return LaunchDescription([
        # Example Robotiq Gripper node (commented out)
        # Node(
        #     package='robotiq_2f_gripper_control',
        #     executable='Robotiq2FGripperTcpNode.py',
        #     name='Robotiq2FGripperTcpNode',
        #     output='screen',
        #     arguments=['192.168.1.11']
        # ),

        Node(
            package='throw_flip_demo',
            executable='throwing_optimiser',
            name='throwing_optimiser',
            output='screen'
        ),

        # Example for recording rosbag (commented out)
        # ExecuteProcess(
        #     cmd=[
        #         'ros2', 'bag', 'record', '-a',
        #         '-o', f'log_{log_time}'
        #     ],
        #     output='screen'
        # ),

        # Node(
        #     package='panda_thrower',
        #     executable='throwing_controller_learning_flip.py',
        #     name='throwing_controller',
        #     output='screen'
        # ),

        # Node(
        #     package='panda_thrower',
        #     executable='optitrack_client.py',
        #     name='optitrack_client',
        #     output='screen'
        # ),

        # Node(
        #     package='panda_thrower',
        #     executable='throwing_planner',
        #     name='throwing_planner',
        #     output='screen'
        # )
    ])
