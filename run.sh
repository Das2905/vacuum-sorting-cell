#!/usr/bin/env bash
# Run a command inside the project's pixi env (ROS 2 Jazzy + MoveIt 2 + Gazebo Harmonic).
#   ./run.sh ros2 launch launch/sim.launch.py [gui:=false]
cd "$(dirname "$0")"
export GZ_IP=127.0.0.1                      # multicast discovery breaks after network changes
export ROS_LOCALHOST_ONLY=1
# a process killed mid-run can leave FastDDS shared-memory ports locked: another node then stops receiving
# (seen: the suction node lost /clock and hung). Before a launch, remove the segments of processes that are gone.
if [ "$1" = "ros2" ] && [ "$2" = "launch" ]; then
  pixi run fastdds shm clean > /dev/null 2>&1 || true
fi
exec pixi run "$@"
