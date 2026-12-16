#!/bin/bash

source /opt/ros/humble/setup.bash
source ~/unitree_ws/unitree_ros2/cyclonedds_ws/install/setup.bash

export ROS_DOMAIN_ID=0
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
unset FASTRTPS_DEFAULT_PROFILES_FILE

export CYCLONEDDS_URI='<CycloneDDS><Domain><General><Interfaces><NetworkInterface name="enp4s0" priority="default" multicast="true" /></Interfaces><AllowMulticast>true</AllowMulticast></General></Domain></CycloneDDS>'

ros2 daemon stop
ros2 daemon start
sleep 5
ros2 topic list -t
