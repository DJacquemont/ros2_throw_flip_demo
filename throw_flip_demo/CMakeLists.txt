cmake_minimum_required(VERSION 3.8)
project(throw_flip_demo)

find_package(ament_cmake REQUIRED)
# find_package(rosidl_default_generators REQUIRED)

# rosidl_generate_interfaces(${PROJECT_NAME}
#   "msg/Commands.msg"
#   "msg/StampedJointState.msg"
#   "msg/Trajectory.msg"
#   "msg/Waypoint.msg"
#   "srv/SetTarget.srv"
# )

ament_export_dependencies(rosidl_default_runtime)
ament_package()
