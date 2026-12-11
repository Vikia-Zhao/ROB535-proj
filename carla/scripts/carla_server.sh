#!/usr/bin/env bash
# Start/stop the packaged CARLA 1.0 (UE5) server headless. Usage: carla_server.sh start|stop|probe
set -u
case "${1:-start}" in
  start|probe)
    : "${CARLA_PACKAGE_ROOT:?Set CARLA_PACKAGE_ROOT to the extracted CARLA 1.0 Linux package}"
    export CARLA_PACKAGE_ROOT
    runner="${CARLA_RUNNER:-$CARLA_PACKAGE_ROOT/Skills/ue58/run-carla-ue58-server/scripts/run_server.sh}"
    [[ -f "$runner" ]] || { echo "CARLA runner missing: $runner" >&2; exit 1; }
    ;;
esac
case "${1:-start}" in
  start) QUALITY=${QUALITY:-Low} DETACH=1 bash "$runner" package ;;
  stop)  pkill -f "[C]arlaUnreal-Linux-Shipping"; pkill -f "[C]arlaUnreal.sh"; sleep 8
         pkill -9 -f "[C]arlaUnreal-Linux-Shipping"; echo "CARLA stopped" ;;
  probe) bash "$runner" probe ;;
esac
