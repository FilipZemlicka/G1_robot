#!/bin/bash

# Base ROS 2 setup
source /opt/ros/humble/setup.bash
source $HOME/unitree_ws/unitree_ros2/cyclonedds_ws/install/setup.bash

export ROS_DOMAIN_ID=0
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
unset FASTRTPS_DEFAULT_PROFILES_FILE

G1_ETH_CONTROLLER="192.168.123.161"
G1_ETH_NX="192.168.123.164"
G1_WIFI_NX="192.168.124.102"

IFACE="enp4s0"

if ping -c 1 -W 1 "$G1_ETH_CONTROLLER" >/dev/null 2>&1 || ping -c 1 -W 1 "$G1_ETH_NX" >/dev/null 2>&1; then
    echo "Using G1 Ethernet / Unitree DDS network: 192.168.123.x"

    export G1_CONNECTION_MODE="ethernet"
    export G1_ROBOT_IP="$G1_ETH_NX"

    export CYCLONEDDS_URI='<CycloneDDS><Domain><General><Interfaces><NetworkInterface name="enp4s0" priority="default" multicast="true" /></Interfaces><AllowMulticast>true</AllowMulticast></General></Domain></CycloneDDS>'

elif ping -c 1 -W 1 "$G1_WIFI_NX" >/dev/null 2>&1; then
    echo "Using G1 Wi-Fi network: 192.168.124.x"

    export G1_CONNECTION_MODE="wifi"
    export G1_ROBOT_IP="$G1_WIFI_NX"

    export CYCLONEDDS_URI='<CycloneDDS><Domain><General><Interfaces><NetworkInterface address="192.168.124.100" priority="default" multicast="true" /></Interfaces><AllowMulticast>true</AllowMulticast></General></Domain></CycloneDDS>'

else
    echo "G1 is not reachable via Ethernet or Wi-Fi."
    return 1 2>/dev/null || exit 1
fi

echo "ROS_DISTRO=$ROS_DISTRO"
echo "ROS_DOMAIN_ID=$ROS_DOMAIN_ID"
echo "RMW_IMPLEMENTATION=$RMW_IMPLEMENTATION"
echo "G1_CONNECTION_MODE=$G1_CONNECTION_MODE"
echo "G1_ROBOT_IP=$G1_ROBOT_IP"
echo "CYCLONEDDS_URI=$CYCLONEDDS_URI"


if [ "$1" = "list" ]; then
    echo "Restarting ROS 2 daemon..."
    ros2 daemon stop
    ros2 daemon start
    sleep 5
    ros2 topic list -t
fi
