cmake_minimum_required(VERSION 3.8)
project(diffbot_slam_sim)

find_package(ament_cmake REQUIRED)

install(
  DIRECTORY config description launch maps rviz worlds
  DESTINATION share/${PROJECT_NAME}
)

ament_package()
