#!/bin/bash

G1_ETH_IP="192.168.123.164"
G1_WIFI_IP="192.168.124.102"

if ping -c 1 -W 1 "$G1_ETH_IP" >/dev/null 2>&1; then
    echo "Using G1 Ethernet: $G1_ETH_IP"
    ssh unitree@"$G1_ETH_IP"
elif ping -c 1 -W 1 "$G1_WIFI_IP" >/dev/null 2>&1; then
    echo "Using G1 Wi-Fi: $G1_WIFI_IP"
    ssh unitree@"$G1_WIFI_IP"
else
    echo "G1 is not reachable via Ethernet or Wi-Fi."
    exit 1
fi
