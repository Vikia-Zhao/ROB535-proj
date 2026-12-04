#!/usr/bin/env bash
# Start/stop the packaged CARLA 1.0 (UE5) server headless. Usage: carla_server.sh start|stop|probe
S=/home/haashim/Carla-1.0-Linux-Shipping/Skills/ue58/run-carla-ue58-server/scripts
export CARLA_PACKAGE_ROOT=/home/haashim/Carla-1.0-Linux-Shipping
case "${1:-start}" in
  start) QUALITY=${QUALITY:-Low} DETACH=1 bash $S/run_server.sh package ;;
  stop)  pkill -f "[C]arlaUnreal-Linux-Shipping"; pkill -f "[C]arlaUnreal.sh"; sleep 8
         pkill -9 -f "[C]arlaUnreal-Linux-Shipping"; echo "CARLA stopped" ;;
  probe) bash $S/run_server.sh probe ;;
esac
