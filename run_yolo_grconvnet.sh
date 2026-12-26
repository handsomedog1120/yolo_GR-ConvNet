#!/bin/bash
# =============================================================================
# run_yolo_grconvnet.sh
# -----------------------------------------------------------------------------
# 一体化启动: deeyea 相机(depth_registration=true) + YOLO 检测 + GR-ConvNet 抓取
#
# 前置:
#   1. 相机已插好 (建议 USB3 口, 避免三流超 USB2 带宽断流)
#   2. 仅用 yolov8-gpu 一个 conda 环境 (同时含 rospy/torch/skimage/ultralytics/scipy)
#
# 用法:
#   ./run_yolo_grconvnet.sh                 # 默认抓 cube(1) 和 cylinder(2)
#   ./run_yolo_grconvnet.sh --grasp-classes 1   # 只抓 cube
#   ./run_yolo_grconvnet.sh --grasp-classes 1,2 --stream-port 8901
#
# 查看实时结果: http://127.0.0.1:8901
#            或 rosrun image_view image_view image:=/yolo_grasp/grconvnet_image
# =============================================================================
set -e

DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
WS="$HOME/forensic_ws"
YOLO_NODE="$HOME/forensic_ws/src/graspnet-baseline/yolo_detect_node.py"
GRCONV_NODE="$DIR/grconvnet_grasp_node.py"
# 两个节点 (YOLO + GR-ConvNet) 统一使用 yolov8-gpu 环境
PY_ENV="${PY_ENV:-$HOME/anaconda3/envs/yolov8-gpu/bin/python}"
YOLO_WEIGHTS="${YOLO_WEIGHTS:-$HOME/blood_hair_dataset/runs/detect/runs/train/blood_cube_cylinder/weights/best.pt}"

source /opt/ros/noetic/setup.bash
source "$WS/devel/setup.bash" --extend
# blood_detect.launch 在 forensic3_detect_ws_v4, orbbec_camera 在 forensic_ws, 两者都要叠加
source "$HOME/forensic3_detect_ws_v4/devel/setup.bash" --extend
export ROS_PACKAGE_PATH="$HOME/forensic_ws/src:$HOME/forensic3_detect_ws_v4/src:${ROS_PACKAGE_PATH:-}"
export PYTHONPATH="/opt/ros/noetic/lib/python3/dist-packages:$DIR${PYTHONPATH:+:$PYTHONPATH}"

if [[ ! -f "$PY_ENV" ]]; then echo "[error] python not found: $PY_ENV" >&2; exit 1; fi
if [[ ! -f "$GRCONV_NODE" ]]; then echo "[error] node not found: $GRCONV_NODE" >&2; exit 1; fi
if [[ ! -f "$YOLO_WEIGHTS" ]]; then echo "[error] YOLO weights not found: $YOLO_WEIGHTS" >&2; exit 1; fi

# 持续订阅 2s 数帧判断相机是否在发流。
# 注意: 不能用 `rostopic echo -n 1` —— 拿到一帧就断开订阅, deeyea 在
# depth_registration=true 的 HW 对齐模式下, 订阅者频繁上下线会导致彩流停发。
camera_ok() {
  timeout 6 /usr/bin/python3 -c "
import rospy, time, sys
from sensor_msgs.msg import Image
rospy.init_node('cam_probe', anonymous=True)
n = [0]
rospy.Subscriber('/camera/color/image_raw', Image, lambda m: n.__setitem__(0, n[0]+1),
                 queue_size=1, buff_size=2**24)
time.sleep(2.0)
sys.exit(0 if n[0] > 0 else 1)
" >/dev/null 2>&1
}

# ---------- roscore ----------
if ! rostopic list >/dev/null 2>&1; then
  echo "[yolo-grconvnet] starting roscore..."
  setsid nohup roscore >/tmp/roscore_grconvnet.log 2>&1 </dev/null &
  for i in $(seq 1 30); do
    rostopic list >/dev/null 2>&1 && break
    sleep 0.3
  done
  rostopic list >/dev/null 2>&1 || { echo "[error] roscore failed" >&2; exit 1; }
else
  echo "[yolo-grconvnet] roscore already running, reuse"
fi

# ---------- deeyea camera (复用现有 blood_detect.launch, 已开 depth_registration) ----------
if camera_ok; then
  echo "[yolo-grconvnet] deeyea camera already publishing, reuse"
  CAM_PID=""
else
  echo "[yolo-grconvnet] starting deeyea camera (blood_detect.launch)..."
  roslaunch forensic3_detector_v4 blood_detect.launch >/tmp/deeyea_grconvnet.log 2>&1 &
  CAM_PID=$!
  for i in $(seq 1 20); do
    camera_ok && break
    sleep 0.5
  done
  camera_ok || \
    { echo "[error] camera not publishing, check /tmp/deeyea_grconvnet.log" >&2; exit 1; }
fi

# ---------- YOLO detector ----------
echo "[yolo-grconvnet] starting YOLO detector..."
"$PY_ENV" "$YOLO_NODE" _weights:="$YOLO_WEIGHTS" _det_topic:=/yolo_grasp/detections \
  _image_topic:=/camera/color/image_raw _publish_vis:=false &
YOLO_PID=$!

sleep 1

# ---------- GR-ConvNet grasp node ----------
echo "[yolo-grconvnet] starting GR-ConvNet grasp node..."
"$PY_ENV" -u "$GRCONV_NODE" "$@" &
GRCONV_PID=$!

cleanup() {
  echo "[yolo-grconvnet] stopping..."
  kill "$YOLO_PID" "$GRCONV_PID" 2>/dev/null || true
  [[ -n "${CAM_PID:-}" ]] && kill "$CAM_PID" 2>/dev/null || true
  wait 2>/dev/null || true
}
trap cleanup EXIT INT TERM

echo "[yolo-grconvnet] running. Result: http://127.0.0.1:8901 (Ctrl+C to stop)"
wait
