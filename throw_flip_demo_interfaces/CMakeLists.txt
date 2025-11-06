cmake_minimum_required(VERSION 3.8)
project(throw_flip_demo_interfaces)

find_package(ament_cmake REQUIRED)
find_package(rosidl_default_generators REQUIRED)
find_package(std_msgs REQUIRED)
find_package(sensor_msgs REQUIRED)

rosidl_generate_interfaces(${PROJECT_NAME}
  "msg/Commands.msg"
  "msg/StampedJointState.msg"
  "msg/Trajectory.msg"
  "msg/Waypoint.msg"
  "msg/Int32Stamped.msg"
  "msg/BoolStamped.msg"
  "srv/SetTarget.srv"
  DEPENDENCIES std_msgs sensor_msgs
)

ament_export_dependencies(rosidl_default_runtime)
ament_package()
