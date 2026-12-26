#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
grconvnet_grasp_node.py
-----------------------
YOLO-guided GR-ConvNet grasp-angle node for the Orbbec deeyea RGB-D camera.

Pipeline:
    deeyea (depth_registration:=true, aligned RGB-D)
        -> yolo_detect_node.py  ( publishes /yolo_grasp/detections JSON )
        -> this node: for each graspable YOLO box, crop a square RGB-D ROI,
           run GR-ConvNet (GenerativeResnet), decode q/angle/width, keep the
           best grasp inside the box, map it back to full-image coordinates,
           and convert the grasp center to 3D camera coordinates.

Run (yolov8-gpu conda env has rospy + torch + skimage + ultralytics together):
    source /opt/ros/noetic/setup.bash
    export PYTHONPATH=/opt/ros/noetic/lib/python3/dist-packages:$PWD
    /home/zf/anaconda3/envs/yolov8-gpu/bin/python grconvnet_grasp_node.py

Topics:
    in  ~color_topic      /camera/color/image_raw        sensor_msgs/Image
    in  ~depth_topic      /camera/depth/image_raw        sensor_msgs/Image (aligned, 16UC1 mm)
    in  ~color_info_topic /camera/color/camera_info      sensor_msgs/CameraInfo
    in  ~detections_topic /yolo_grasp/detections         std_msgs/String (JSON)
    out ~result_topic     /yolo_grasp/grconvnet_image    sensor_msgs/Image
    out ~poses_topic      /yolo_grasp/grasp_poses        geometry_msgs/PoseArray

Display:
    * ROS image topic /yolo_grasp/grconvnet_image
    * HTTP MJPEG stream http://127.0.0.1:<stream_port>  (default 8901)

Angle convention:
    GR-ConvNet's ang_img = atan2(sin, cos) / 2, in radians, range [-90, 90) deg.
    It is the orientation of the grasp rectangle's long axis in the image plane
    (same convention as utils/dataset_processing/grasp.py). Positive = counter-
    clockwise from horizontal. The rotated rectangle drawn on the image is built
    with Grasp.as_gr (identical to official plot_grasp and Cornell labels): its
    long axis is the gripper opening direction, short axis is the finger width.
"""

import argparse
import glob
import json
import math
import os
import re
import sys
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np
import rospy
import torch
from geometry_msgs.msg import Pose, PoseArray
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import String
from scipy.spatial.transform import Rotation

# numpy 2.x removed several aliases still used by the original grasp.py.
if not hasattr(np, "int"):
    np.int = int
if not hasattr(np, "float"):
    np.float = float
if not hasattr(np, "bool"):
    np.bool = bool

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT_DIR)

from inference.post_process import post_process_output  # noqa: E402
from utils.dataset_processing.grasp import Grasp, detect_grasps  # noqa: E402

DEFAULT_MODEL = os.path.join(
    ROOT_DIR, "trained-models",
    "cornell-randsplit-rgbd-grconvnet3-drop1-ch32", "epoch_19_iou_0.98")


def resolve_model_path(path):
    """If `path` is a fine-tuning log directory, pick the best epoch_*_iou_* checkpoint."""
    if not os.path.isdir(path):
        return path
    cands = glob.glob(os.path.join(path, "epoch_*_iou_*"))
    if not cands:
        raise FileNotFoundError("No epoch_*_iou_* checkpoint in " + path)

    def iou_of(p):
        m = re.search(r"_iou_([0-9.]+)$", os.path.basename(p))
        return float(m.group(1)) if m else -1.0

    def epoch_of(p):
        m = re.search(r"epoch_(\d+)_", os.path.basename(p))
        return int(m.group(1)) if m else -1

    best = max(cands, key=lambda p: (iou_of(p), epoch_of(p)))
    print("[grconvnet] --model is a directory, auto-selected best checkpoint: %s (iou=%.2f)"
          % (best, iou_of(best)), flush=True)
    return best


_STREAM = {"jpeg": b"", "lock": threading.Lock()}


def parse_args():
    p = argparse.ArgumentParser(description="YOLO-guided GR-ConvNet grasp angle")
    p.add_argument("--model", default=DEFAULT_MODEL, help="Path to GR-ConvNet saved model")
    p.add_argument("--input-size", type=int, default=224)
    p.add_argument("--color-topic", default="/camera/color/image_raw")
    p.add_argument("--depth-topic", default="/camera/depth/image_raw")
    p.add_argument("--color-info-topic", default="/camera/color/camera_info")
    p.add_argument("--detections-topic", default="/yolo_grasp/detections")
    p.add_argument("--result-topic", default="/yolo_grasp/grconvnet_image")
    p.add_argument("--poses-topic", default="/yolo_grasp/grasp_poses")
    p.add_argument("--depth-scale", type=float, default=0.001,
                   help="16UC1 depth -> meters factor (Orbbec default 0.001)")
    p.add_argument("--depth-norm", choices=("train", "camera"), default="train",
                   help="train = clip(d-mean,-1,1) on meters (matches Cornell training); "
                        "camera = d/255-mean (original repo CameraData)")
    p.add_argument("--min-depth", type=float, default=0.10)
    p.add_argument("--max-depth", type=float, default=2.0)
    p.add_argument("--grasp-classes", default="1,2",
                   help="Comma separated YOLO class ids to grasp (blood=0, cube=1, cylinder=2)")
    p.add_argument("--box-pad", type=float, default=0.40,
                   help="Extra padding around the YOLO box as a fraction of box size "
                        "(more context matches Cornell training distribution)")
    p.add_argument("--q-thresh", type=float, default=0.35,
                   help="Minimum grasp quality to accept a GR-ConvNet prediction "
                        "(low-quality frames are skipped instead of causing jumps)")
    p.add_argument("--infer-hz", type=float, default=10.0)
    p.add_argument("--smooth-alpha", type=float, default=0.75,
                   help="EMA weight on history for angle smoothing (0=off, 0.95=very stable)")
    p.add_argument("--stream-port", type=int, default=8901, help="HTTP MJPEG port, 0 disables")
    p.add_argument("--no-display", action="store_true")
    p.add_argument("--cpu", action="store_true")
    return p.parse_args(rospy.myargv()[1:])


# ---------------------------------------------------------------------------
# ROS <-> numpy (no cv_bridge needed)
# ---------------------------------------------------------------------------
def image_msg_to_bgr(msg):
    h, w = int(msg.height), int(msg.width)
    data = np.frombuffer(msg.data, dtype=np.uint8)
    enc = (msg.encoding or "").lower()
    if enc in ("rgb8",):
        return cv2.cvtColor(data.reshape(h, w, 3), cv2.COLOR_RGB2BGR)
    if enc in ("bgr8",):
        return data.reshape(h, w, 3).copy()
    if enc in ("mono8", "8uc1"):
        return cv2.cvtColor(data.reshape(h, w), cv2.COLOR_GRAY2BGR)
    ch = int(msg.step) // w if w else 0
    if ch == 1:
        return cv2.cvtColor(data.reshape(h, w), cv2.COLOR_GRAY2BGR)
    if ch == 3:
        arr = data.reshape(h, w, 3)
        return arr if enc.startswith("bgr") else cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
    raise ValueError("unsupported image encoding: %s" % msg.encoding)


def bgr_to_image_msg(bgr, header=None):
    bgr = np.ascontiguousarray(bgr, dtype=np.uint8)
    h, w = bgr.shape[:2]
    ch = 1 if bgr.ndim == 2 else bgr.shape[2]
    msg = Image()
    msg.height = h
    msg.width = w
    msg.encoding = "mono8" if ch == 1 else "bgr8"
    msg.is_bigendian = 0
    msg.step = w * ch
    msg.data = bgr.tobytes()
    if header is not None:
        msg.header = header
    return msg


def decode_depth(msg, scale):
    """Return depth in meters as float32 HxW."""
    if msg.encoding in ("16UC1", "mono16"):
        dtype = np.dtype(">u2" if msg.is_bigendian else "<u2")
        rows = np.frombuffer(msg.data, dtype=dtype).reshape(msg.height, msg.step // 2)
        return rows[:, :msg.width].astype(np.float32) * scale
    if msg.encoding in ("32FC1",):
        dtype = np.dtype(">f4" if msg.is_bigendian else "<f4")
        rows = np.frombuffer(msg.data, dtype=dtype).reshape(msg.height, msg.step // 4)
        return rows[:, :msg.width].astype(np.float32)
    raise ValueError("unsupported depth encoding: %s" % msg.encoding)


# ---------------------------------------------------------------------------
# HTTP MJPEG stream (headless conda OpenCV friendly)
# ---------------------------------------------------------------------------
class StreamHandler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        route = self.path.split("?", 1)[0]
        if route in ("/", "/index.html"):
            html = (
                "<!DOCTYPE html><html><head><meta charset='utf-8'>"
                "<title>YOLO + GR-ConvNet grasp angle</title>"
                "<style>body{margin:0;background:#111;color:#eee;font-family:sans-serif;"
                "text-align:center}img{max-width:100vw;max-height:88vh}"
                "h3{font-weight:500;margin:8px;font-size:16px}</style></head>"
                "<body><h3>YOLO + GR-ConvNet grasp angle</h3>"
                "<img id='v' src='/snapshot.jpg'>"
                "<script>var v=document.getElementById('v');"
                "setInterval(function(){v.src='/snapshot.jpg?t='+Date.now();},250);"
                "</script></body></html>"
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(html)))
            self.end_headers()
            self.wfile.write(html)
            return
        if route == "/snapshot.jpg":
            with _STREAM["lock"]:
                jpeg = _STREAM["jpeg"]
            if not jpeg:
                self.send_error(503, "waiting for first frame")
                return
            self.send_response(200)
            self.send_header("Content-Type", "image/jpeg")
            self.send_header("Content-Length", str(len(jpeg)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(jpeg)
            return
        self.send_error(404)


class GraspTrack(object):
    """EMA-smoothed grasp angle for one tracked object."""
    def __init__(self, cls_id, box, angle_deg, center, width_m, width_px, score, now):
        self.cls_id = cls_id
        self.box = [float(v) for v in box]
        self.angle_deg = angle_deg
        self.center = center
        self.width_m = width_m
        self.width_px = width_px
        self.score = score
        self.last_seen = now


def angle_diff_deg(a, b):
    """Difference between two image-plane angles modulo 180 deg."""
    return (a - b + 90.0) % 180.0 - 90.0


def draw_label(vis, text, tx, ty, color, scale=0.5):
    """Single-pass text over a translucent dark strip (no ghosting, border-safe)."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    thick = 1
    (tw, th), baseline = cv2.getTextSize(text, font, scale, thick)
    pad = 3
    h, w = vis.shape[:2]
    x0, y0 = max(tx - pad, 0), max(ty - th - pad, 0)
    x1, y1 = min(tx + tw + pad, w), min(ty + baseline + pad, h)
    if x1 > x0 and y1 > y0:
        roi = vis[y0:y1, x0:x1]
        vis[y0:y1, x0:x1] = cv2.addWeighted(roi, 0.35, np.zeros_like(roi), 0.65, 0)
    cv2.putText(vis, text, (tx, ty), font, scale, color, thick, cv2.LINE_AA)


class YoloGrconvNetNode(object):
    def __init__(self, args):
        self.args = args
        self.color_msg = None
        self.depth_msg = None
        self.info_msg = None
        self.detections = []
        self.det_size = (0, 0)
        self.color_bgr = None
        self.last_elapsed = 0.0
        self.last_stream_time = 0.0
        self.tracks = []
        self.track_lock = threading.Lock()
        self._stop = threading.Event()

        self.grasp_classes = set()
        for tok in args.grasp_classes.split(","):
            tok = tok.strip()
            if tok:
                self.grasp_classes.add(int(tok))
        rospy.loginfo("Graspable YOLO class ids: %s", sorted(self.grasp_classes))

        # Load GR-ConvNet (torch.load pickles the whole GenerativeResnet module)
        model_path = resolve_model_path(args.model)
        rospy.loginfo("Loading GR-ConvNet: %s", model_path)
        self.device = torch.device("cuda" if (torch.cuda.is_available() and not args.cpu)
                                   else "cpu")
        self.net = torch.load(model_path, map_location=self.device, weights_only=False)
        self.net.to(self.device)
        self.net.eval()
        rospy.loginfo("GR-ConvNet loaded on %s", self.device)

        self.pose_pub = rospy.Publisher(args.poses_topic, PoseArray, queue_size=1)
        self.image_pub = rospy.Publisher(args.result_topic, Image, queue_size=1)
        rospy.Subscriber(args.color_topic, Image, self.on_color, queue_size=1, buff_size=2 ** 24)
        rospy.Subscriber(args.depth_topic, Image, self.on_depth, queue_size=1, buff_size=2 ** 24)
        rospy.Subscriber(args.color_info_topic, CameraInfo, self.on_info, queue_size=1)
        rospy.Subscriber(args.detections_topic, String, self.on_detections, queue_size=1)

        self.display = not args.no_display
        if self.display:
            try:
                cv2.namedWindow("YOLO + GR-ConvNet", cv2.WINDOW_NORMAL)
            except cv2.error:
                self.display = False
                rospy.logwarn("OpenCV GUI unavailable; use ROS topic or HTTP stream")

        if args.stream_port > 0:
            server = ThreadingHTTPServer(("0.0.0.0", args.stream_port), StreamHandler)
            server.daemon_threads = True
            threading.Thread(target=server.serve_forever, daemon=True).start()
            rospy.loginfo("HTTP stream: http://127.0.0.1:%d", args.stream_port)

        self.infer_thread = threading.Thread(target=self._infer_loop, daemon=True)
        self.infer_thread.start()

    # ---------------- callbacks ----------------
    def on_color(self, msg):
        self.color_msg = msg

    def on_depth(self, msg):
        self.depth_msg = msg

    def on_info(self, msg):
        self.info_msg = msg

    def on_detections(self, msg):
        try:
            payload = json.loads(msg.data)
            self.detections = payload.get("detections", [])
            w, h = int(payload.get("width", 0)), int(payload.get("height", 0))
            if w > 0 and h > 0:
                self.det_size = (w, h)
        except Exception as exc:
            rospy.logwarn_throttle(2.0, "bad detection JSON: %s", exc)

    # ---------------- GR-ConvNet inference on a square ROI ----------------
    def prepare_roi(self, rgb_roi, depth_roi):
        """Reproduce CameraData.get_data normalization: /255 - mean, channels [depth, rgb]."""
        size = self.args.input_size
        rgb = cv2.resize(rgb_roi, (size, size), interpolation=cv2.INTER_LINEAR)   # RGB uint8
        dep = cv2.resize(depth_roi, (size, size), interpolation=cv2.INTER_LINEAR) # meters float32

        rgb_f = rgb.astype(np.float32) / 255.0
        rgb_f -= rgb_f.mean()
        dep_f = dep.astype(np.float32)
        # Zero-out invalid depth before normalizing so it does not skew the mean.
        valid = (dep_f >= self.args.min_depth) & (dep_f <= self.args.max_depth)
        if valid.any():
            dep_f = np.where(valid, dep_f, np.median(dep_f[valid]))
        if self.args.depth_norm == "train":
            # Matches Cornell training: DepthImage.normalise() = clip(d - mean, -1, 1), d in meters
            dep_f = np.clip(dep_f - dep_f.mean(), -1.0, 1.0)
        else:
            # Original repo CameraData.get_depth() uses image.Image.normalise() = d/255 - mean
            dep_f = dep_f / 255.0
            dep_f -= dep_f.mean()

        rgb_f = rgb_f.transpose(2, 0, 1)
        dep_f = dep_f[None, :, :]
        x = np.concatenate((dep_f, rgb_f), axis=0)  # (4, 224, 224)
        return torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)).unsqueeze(0).to(self.device)

    def predict_roi(self, bgr, depth_m, det):
        """Return (angle_deg, center_uv, width_px_full, grasp_rect_points_full, q) or None."""
        x1, y1, x2, y2 = [float(v) for v in det["bbox"]]
        h, w = depth_m.shape
        pad = self.args.box_pad
        bw, bh = x2 - x1, y2 - y1
        # Expand to a square ROI so resizing to 224x224 does not skew the angle.
        cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
        side = max(bw, bh) * (1.0 + 2.0 * pad)
        rx0 = int(max(0, round(cx - side / 2.0)))
        ry0 = int(max(0, round(cy - side / 2.0)))
        rx1 = int(min(w, round(cx + side / 2.0)))
        ry1 = int(min(h, round(cy + side / 2.0)))
        if rx1 - rx0 < 8 or ry1 - ry0 < 8:
            return None

        rgb_roi = cv2.cvtColor(bgr[ry0:ry1, rx0:rx1], cv2.COLOR_BGR2RGB)
        depth_roi = depth_m[ry0:ry1, rx0:rx1]

        x = self.prepare_roi(rgb_roi, depth_roi)
        with torch.no_grad():
            pred = self.net.predict(x)
        q_img, ang_img, width_img = post_process_output(
            pred["pos"], pred["cos"], pred["sin"], pred["width"])

        grasps = detect_grasps(q_img, ang_img, width_img, no_grasps=3)
        if not grasps:
            return None

        # Pick the highest-quality grasp whose center falls near the target box.
        size = self.args.input_size
        roi_w, roi_h = rx1 - rx0, ry1 - ry0
        best = None
        for g in grasps:
            gy, gx = g.center  # in 224-coords (row, col)
            u = rx0 + (gx / float(size)) * roi_w
            v = ry0 + (gy / float(size)) * roi_h
            quality = float(q_img[int(gy), int(gx)])
            in_box = (x1 - 0.2 * bw <= u <= x2 + 0.2 * bw and
                      y1 - 0.2 * bh <= v <= y2 + 0.2 * bh)
            if quality < self.args.q_thresh:
                continue
            score = quality + (0.5 if in_box else 0.0)
            if best is None or score > best[0]:
                best = (score, g, u, v, quality)
        if best is None:
            return None

        _, g, u, v, quality = best
        scale = roi_w / float(size)  # square ROI -> uniform scale
        w_px_full = float(g.length) * scale
        angle_deg = math.degrees(float(g.angle))
        # Build a full-image Grasp to obtain its 4 corner points for drawing.
        full_grasp = Grasp(np.array([v, u]), g.angle, w_px_full, w_px_full / 2.0)
        pts = full_grasp.as_gr.points  # 4x2 as (row, col)
        rect_xy = np.array([[p[1], p[0]] for p in pts], dtype=np.float32)
        return angle_deg, (u, v), w_px_full, rect_xy, quality

    # ---------------- track / smoothing ----------------
    def update_tracks(self, detections, results, now):
        """results: {det_index: (angle_deg, center, width_m, rect_xy, q)}"""
        pairs = []
        used = set()
        for di, det in enumerate(detections):
            try:
                cls_id = int(det["cls"])
                x1, y1, x2, y2 = [float(v) for v in det["bbox"]]
            except Exception:
                continue
            if cls_id not in self.grasp_classes:
                continue
            dcx, dcy = (x1 + x2) * 0.5, (y1 + y2) * 0.5
            limit = max(60.0, 0.7 * max(x2 - x1, y2 - y1))
            best = None
            for ti, tr in enumerate(self.tracks):
                if ti in used or tr.cls_id != cls_id:
                    continue
                bx1, by1, bx2, by2 = tr.box
                dist = math.hypot(dcx - (bx1 + bx2) * 0.5, dcy - (by1 + by2) * 0.5)
                if dist <= limit and (best is None or dist < best[0]):
                    best = (dist, ti)
            if best is not None:
                used.add(best[1])
                pairs.append((di, best[1]))

        paired = set(di for di, _ in pairs)
        alpha = float(np.clip(self.args.smooth_alpha, 0.0, 0.95))
        for di, ti in pairs:
            tr = self.tracks[ti]
            det = detections[di]
            tr.box = [float(v) for v in det["bbox"]]
            tr.last_seen = now
            if di in results:
                ang, center, width_m, width_px, q = results[di]
                d = angle_diff_deg(ang, tr.angle_deg)
                tr.angle_deg = (tr.angle_deg + (1.0 - alpha) * d) % 180.0
                tr.center = (alpha * tr.center[0] + (1.0 - alpha) * center[0],
                             alpha * tr.center[1] + (1.0 - alpha) * center[1])
                tr.width_m = alpha * tr.width_m + (1.0 - alpha) * width_m
                tr.width_px = alpha * tr.width_px + (1.0 - alpha) * width_px
                tr.score = q

        for di, (ang, center, width_m, width_px, q) in results.items():
            if di in paired or di >= len(detections):
                continue
            det = detections[di]
            try:
                cls_id = int(det["cls"])
            except Exception:
                continue
            if cls_id not in self.grasp_classes:
                continue
            self.tracks.append(GraspTrack(cls_id, det["bbox"], ang, center, width_m, width_px, q, now))
        self.tracks = [t for t in self.tracks if now - t.last_seen <= 1.0]

    # ---------------- inference loop ----------------
    def run_inference(self):
        color_msg, depth_msg, info_msg = self.color_msg, self.depth_msg, self.info_msg
        if color_msg is None or depth_msg is None:
            return
        grab = False
        for det in self.detections:
            try:
                if int(det["cls"]) in self.grasp_classes:
                    grab = True
                    break
            except Exception:
                continue
        if not grab:
            return

        try:
            bgr = image_msg_to_bgr(color_msg)
            depth_m = decode_depth(depth_msg, self.args.depth_scale)
        except Exception:
            rospy.logerr_throttle(5.0, "image/depth decode failed:\n%s", traceback.format_exc())
            return

        fx = fy = cx = cy = 0.0
        if info_msg is not None:
            fx, fy, cx, cy = info_msg.K[0], info_msg.K[4], info_msg.K[2], info_msg.K[5]

        started = time.monotonic()
        results = {}
        for di, det in enumerate(self.detections):
            try:
                cls_id = int(det["cls"])
            except Exception:
                continue
            if cls_id not in self.grasp_classes:
                continue
            try:
                out = self.predict_roi(bgr, depth_m, det)
            except Exception:
                rospy.logerr_throttle(5.0, "GR-ConvNet inference failed:\n%s", traceback.format_exc())
                continue
            if out is None:
                continue
            angle_deg, center, w_px_full, rect_xy, q = out
            u, v = center
            # 3D position from depth at grasp center (median of a small patch)
            ui, vi = int(round(u)), int(round(v))
            patch = depth_m[max(0, vi - 3):vi + 4, max(0, ui - 3):ui + 4]
            valid = patch[(patch >= self.args.min_depth) & (patch <= self.args.max_depth)]
            z = float(np.median(valid)) if len(valid) else 0.0
            width_m = w_px_full * z / fx if fx > 0 else 0.0
            results[di] = (angle_deg, center, width_m, w_px_full, q)

        elapsed = time.monotonic() - started
        now = time.monotonic()
        with self.track_lock:
            self.update_tracks(self.detections, results, now)
            snapshot = [self._snapshot(t) for t in self.tracks]
        self.last_elapsed = elapsed
        self.publish_poses(snapshot, color_msg.header, fx, fy, cx, cy)
        rospy.loginfo("GR-ConvNet targets=%d grasped=%d %.0fms",
                      len(self.detections), len(results), elapsed * 1000)

    @staticmethod
    def _snapshot(track):
        return {
            "cls": track.cls_id, "angle_deg": track.angle_deg,
            "center": track.center, "width_m": track.width_m,
            "width_px": track.width_px, "score": track.score, "box": track.box,
        }

    def publish_poses(self, tracks, header, fx, fy, cx, cy):
        msg = PoseArray()
        if header is not None:
            msg.header.stamp = header.stamp
            msg.header.frame_id = header.frame_id
        for t in tracks:
            u, v = t["center"]
            z = 0.0
            if self.depth_msg is not None:
                try:
                    depth_m = decode_depth(self.depth_msg, self.args.depth_scale)
                    ui, vi = int(round(u)), int(round(v))
                    patch = depth_m[max(0, vi - 3):vi + 4, max(0, ui - 3):ui + 4]
                    valid = patch[(patch >= self.args.min_depth) & (patch <= self.args.max_depth)]
                    z = float(np.median(valid)) if len(valid) else 0.0
                except Exception:
                    pass
            pose = Pose()
            if fx > 0 and z > 0:
                pose.position.x = (u - cx) * z / fx
                pose.position.y = (v - cy) * z / fy
                pose.position.z = z
            # yaw around optical axis = grasp angle (deg -> rad)
            q = Rotation.from_euler("z", math.radians(t["angle_deg"])).as_quat()
            pose.orientation.x, pose.orientation.y = q[0], q[1]
            pose.orientation.z, pose.orientation.w = q[2], q[3]
            msg.poses.append(pose)
        self.pose_pub.publish(msg)

    # ---------------- display ----------------
    def draw_overlay(self, vis, detections, tracks, elapsed):
        class_colors = {0: (0, 0, 255), 1: (0, 255, 0), 2: (255, 165, 0)}
        for det in detections:
            try:
                cls_id = int(det["cls"])
                x1, y1, x2, y2 = [int(round(float(v))) for v in det["bbox"]]
            except Exception:
                continue
            color = class_colors.get(cls_id, (255, 255, 0))
            cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
            label = "%s %.2f" % (det.get("name", cls_id), float(det.get("score", 0.0)))
            cv2.putText(vis, label, (x1, max(y1 - 6, 14)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)

        for t in tracks:
            color = class_colors.get(t["cls"], (0, 255, 255))
            ang = t["angle_deg"]
            u, v = t["center"]
            w_px = float(np.clip(t["width_px"], 20.0, 220.0))
            # Draw the exact Cornell/GR-ConvNet grasp rectangle via Grasp.as_gr,
            # identical to the official plot_grasp() and the training labels.
            # Long axis = gripper opening direction; short axis = finger width.
            g = Grasp(np.array([v, u]), math.radians(ang), w_px, w_px / 2.0)
            pts = g.as_gr.points  # 4x2 as (row, col)
            poly = np.array([[int(round(p[1])), int(round(p[0]))] for p in pts], dtype=np.int32)
            grasp_color = (255, 255, 0)  # cyan in BGR, distinct from green YOLO box
            cv2.polylines(vis, [poly], True, grasp_color, 2, cv2.LINE_AA)
            # Center dot
            cv2.circle(vis, (int(round(u)), int(round(v))), 3, grasp_color, -1)
            # Width in mm only when depth was valid; otherwise omit to avoid "w=0mm"
            w_mm = t["width_m"] * 1000.0
            w_str = "w=%.0fmm" % w_mm if w_mm > 1.0 else "w=--"
            text = "theta=%.0fdeg  %s  q=%.2f" % (ang, w_str, t["score"])
            tx, ty = int(u) + 8, max(int(v) - 10, 32)
            # Draw on a translucent dark strip instead of stacking a thick black
            # outline: cv2.putText with thickness>1 expands asymmetrically, so a
            # thick outline + thin fill at the same coords produces a ghost/double
            # image. A single-pass fill over a dark strip is crisp everywhere.
            draw_label(vis, text, tx, ty, grasp_color, scale=0.5)

        h, w = vis.shape[:2]
        cv2.rectangle(vis, (0, 0), (w, 30), (25, 25, 25), -1)
        cv2.putText(vis, "YOLO+GR-ConvNet  targets:%d  %.0fms" % (len(tracks), elapsed * 1000),
                    (10, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1, cv2.LINE_AA)
        return vis

    def present(self, vis, header):
        self.image_pub.publish(bgr_to_image_msg(vis, header))
        now = time.monotonic()
        if now - self.last_stream_time >= 1.0 / 15.0:
            self.last_stream_time = now
            ok, buf = cv2.imencode(".jpg", vis, [cv2.IMWRITE_JPEG_QUALITY, 85])
            if ok:
                with _STREAM["lock"]:
                    _STREAM["jpeg"] = buf.tobytes()
        if self.display:
            cv2.imshow("YOLO + GR-ConvNet", vis)
            cv2.waitKey(1)

    def _infer_loop(self):
        interval = 1.0 / max(self.args.infer_hz, 0.1)
        while not rospy.is_shutdown() and not self._stop.is_set():
            t0 = time.monotonic()
            try:
                self.run_inference()
            except Exception:
                rospy.logerr_throttle(5.0, "inference failed:\n%s", traceback.format_exc())
            remain = interval - (time.monotonic() - t0)
            if remain > 0:
                time.sleep(remain)

    def spin(self):
        rate = rospy.Rate(60)
        last = None
        rospy.loginfo("Waiting for color, depth, camera_info and YOLO detections...")
        while not rospy.is_shutdown():
            cmsg = self.color_msg
            if cmsg is None or cmsg is last:
                rate.sleep()
                continue
            last = cmsg
            try:
                bgr = image_msg_to_bgr(cmsg)
            except Exception:
                continue
            with self.track_lock:
                tracks = [self._snapshot(t) for t in self.tracks]
            vis = self.draw_overlay(bgr.copy(), self.detections, tracks, self.last_elapsed)
            self.present(vis, cmsg.header)
            rate.sleep()


def main():
    args = parse_args()
    rospy.init_node("grconvnet_grasp_node")
    node = YoloGrconvNetNode(args)
    try:
        node.spin()
    finally:
        node._stop.set()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
