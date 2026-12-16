#!/bin/bash

IFACE="enp4s0"

echo "Setting dual network for G1 + internet on $IFACE..."

sudo ip addr flush dev "$IFACE"
sudo ip addr add 192.168.123.100/24 dev "$IFACE"
sudo ip addr add 192.168.124.100/24 dev "$IFACE"
sudo ip link set "$IFACE" up

sudo ip route replace default via 192.168.124.1 dev "$IFACE"

sudo resolvectl dns "$IFACE" 8.8.8.8 1.1.1.1
sudo resolvectl domain "$IFACE" "~."

echo
echo "Current network:"
ip a show "$IFACE"
echo
ip route

echo
echo "Testing G1 and internet..."
ping -c 1 -W 1 192.168.123.164 && echo "G1 Ethernet NX OK" || echo "G1 Ethernet NX not reachable"
ping -c 1 -W 1 192.168.123.161 && echo "G1 controller OK" || echo "G1 controller not reachable"
ping -c 1 -W 1 192.168.124.102 && echo "G1 Wi-Fi OK" || echo "G1 Wi-Fi not reachable"
ping -c 1 -W 1 8.8.8.8 && echo "Internet IP OK" || echo "Internet IP not reachable"
