#!/bin/bash

source /opt/ros/humble/setup.bash
source $HOME/unitree_ws/unitree_ros2/cyclonedds_ws/install/setup.bash

export ROS_DOMAIN_ID=0
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
export ROS_LOCALHOST_ONLY=0
unset FASTRTPS_DEFAULT_PROFILES_FILE

# PC interface connected to router
IFACE="enp4s0"

# Real G1 addresses in your router network
G1_CONTROLLER="192.168.124.161"
G1_ETH_NX="192.168.123.164"
G1_WIFI_NX="192.168.124.102"

export CYCLONEDDS_URI="<CycloneDDS>
  <Domain>
    <General>
      <Interfaces>
        <NetworkInterface name=\"${IFACE}\" priority=\"default\" multicast=\"true\" />
      </Interfaces>
      <AllowMulticast>true</AllowMulticast>
    </General>
  </Domain>
</CycloneDDS>"

echo "ROS_DISTRO=$ROS_DISTRO"
echo "ROS_DOMAIN_ID=$ROS_DOMAIN_ID"
echo "RMW_IMPLEMENTATION=$RMW_IMPLEMENTATION"
echo "ROS_LOCALHOST_ONLY=$ROS_LOCALHOST_ONLY"
echo "IFACE=$IFACE"
echo "CYCLONEDDS_URI=$CYCLONEDDS_URI"

echo
echo "Testing connectivity:"
ping -c 1 -W 1 $G1_WIFI_NX && echo "G1 Wi-Fi NX OK: $G1_WIFI_NX" || echo "G1 Wi-Fi NX NOT reachable: $G1_WIFI_NX"
ping -c 1 -W 1 $G1_ETH_NX && echo "G1 Ethernet NX OK: $G1_ETH_NX" || echo "G1 Ethernet NX NOT reachable: $G1_ETH_NX"
ping -c 1 -W 1 $G1_CONTROLLER && echo "G1 controller OK: $G1_CONTROLLER" || echo "G1 controller NOT reachable: $G1_CONTROLLER"

echo
echo "Restarting ROS 2 daemon..."
ros2 daemon stop >/dev/null 2>&1
sleep 1
ros2 daemon start >/dev/null 2>&1
sleep 2

echo
echo "ROS 2 topics:"
ros2 topic list -t
