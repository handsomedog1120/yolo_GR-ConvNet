#!/usr/bin/env bash
# One-shot Cornell-format RGB-D grasp data collection from the deeyea camera.
# Starts roscore + deeyea camera (blood_detect.launch), then collect_grasp_data.py.
# All arguments are forwarded to collect_grasp_data.py.
#
# Examples:
#   ./run_collect_data.sh --out /home/zf/grasp_dataset --session cube --auto --interval 0.6
#   ./run_collect_data.sh --session cube --require-yolo --auto --interval 0.8
#   ./run_collect_data.sh --session cube            # manual: Enter to save, q to quit

set -u
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
HOME_DIR="$HOME"
PY_ENV="${PY_ENV:-$HOME_DIR/anaconda3/envs/yolov8-gpu/bin/python}"
YOLO_NODE="$HOME_DIR/forensic_ws/src/graspnet-baseline/yolo_detect_node.py"
YOLO_WEIGHTS="${YOLO_WEIGHTS:-$HOME_DIR/blood_hair_dataset/runs/detect/runs/train/blood_cube_cylinder/weights/best.pt}"
CAM_LAUNCH="blood_detect.launch"

source /opt/ros/noetic/setup.bash
source "$HOME_DIR/forensic_ws/devel/setup.bash" --extend
source "$HOME_DIR/forensic3_detect_ws_v4/devel/setup.bash" --extend
export ROS_PACKAGE_PATH="$HOME_DIR/forensic_ws/src:$HOME_DIR/forensic3_detect_ws_v4/src:${ROS_PACKAGE_PATH:-}"
export PYTHONPATH="/opt/ros/noetic/lib/python3/dist-packages:$DIR${PYTHONPATH:+:$PYTHONPATH}"

echo "[collect] starting roscore..."
if ! rostopic list >/dev/null 2>&1; then
  roscore >/tmp/collect_roscore.log 2>&1 &
  ROSCORE_PID=$!
  for i in $(seq 1 30); do
    rostopic list >/dev/null 2>&1 && break
    sleep 0.2
  done
else
  echo "[collect] roscore already running, reuse"
fi

camera_ok() {
  timeout 8 /usr/bin/python3 -c "
import rospy, time, sys
from sensor_msgs.msg import Image
rospy.init_node('cam_probe_collect', anonymous=True)
n = [0]
rospy.Subscriber('/camera/color/image_raw', Image, lambda m: n.__setitem__(0, n[0]+1),
                 queue_size=1, buff_size=2**24)
time.sleep(2.0)
sys.exit(0 if n[0] > 0 else 1)
" >/dev/null 2>&1
}

if camera_ok; then
  echo "[collect] deeyea camera already publishing, reuse"
  CAM_PID=""
else
  echo "[collect] starting deeyea camera ($CAM_LAUNCH)..."
  roslaunch forensic3_detector_v4 "$CAM_LAUNCH" >/tmp/collect_camera.log 2>&1 &
  CAM_PID=$!
  ok=0
  for i in $(seq 1 30); do
    if camera_ok; then ok=1; break; fi
    sleep 0.5
  done
  if [ "$ok" -ne 1 ]; then
    echo "[error] camera not publishing, check /tmp/collect_camera.log"
    kill "$CAM_PID" 2>/dev/null || true
    exit 1
  fi
fi

YOLO_PID=""
for a in "$@"; do
  if [ "$a" = "--require-yolo" ]; then
    echo "[collect] starting YOLO detector for --require-yolo..."
    "$PY_ENV" "$YOLO_NODE" _weights:="$YOLO_WEIGHTS" _det_topic:=/yolo_grasp/detections \
      _image_topic:=/camera/color/image_raw _publish_vis:=false >/tmp/collect_yolo.log 2>&1 &
    YOLO_PID=$!
    break
  fi
done

cleanup() {
  echo "[collect] stopping..."
  [ -n "${YOLO_PID:-}" ] && kill "$YOLO_PID" 2>/dev/null || true
  [ -n "${CAM_PID:-}" ] && kill "$CAM_PID" 2>/dev/null || true
  [ -n "${ROSCORE_PID:-}" ] && kill "$ROSCORE_PID" 2>/dev/null || true
  wait 2>/dev/null || true
}
trap cleanup EXIT INT TERM

"$PY_ENV" -u "$DIR/collect_grasp_data.py" "$@"
