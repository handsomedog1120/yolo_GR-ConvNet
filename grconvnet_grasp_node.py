#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
grconvnet_grasp_node.py
-----------------------
YOLO-guided GR-ConvNet grasp-angle node for the Orbbec deeyea RGB-D camera.

Pipeline:
    deeyea (depth_registration:=true, aligned RGB-D)
        -> yolo_detect_node.py  ( publishes /yolo_grasp/detections JSON )
        -> this node: for each graspable YOLO box, extract a border-padded
           strictly-square RGB-D ROI at training-consistent scale, clean/inpaint
           invalid IR-shadow depth holes BEFORE resizing, run GR-ConvNet, pool
           quality-weighted (cos 2*theta, sin 2*theta) strictly inside the YOLO
           target box, fuse geometric short-axis cues for elongated objects
           (e.g. lying cylinders), smooth in double-angle vector space with
           4-fold symmetry locking for cubes, and publish 2D overlay + 3D poses.

Run (yolov8-gpu conda env):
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
    theta in [-90, 90) deg, counter-clockwise from horizontal (+u) in the image
    plane (identical to utils/dataset_processing/grasp.py). Long axis of the
    drawn rectangle = gripper opening/closing direction; the two short thicker
    plates = parallel gripper fingers.
    In ROS camera_color_optical_frame (+X right, +Y down, +Z forward), an image
    opening axis (+cos theta, -sin theta, 0) corresponds to yaw = -theta around +Z.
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
from scipy.spatial.transform import Rotation
from sensor_msgs.msg import CameraInfo, Image
from skimage.filters import gaussian
from std_msgs.msg import String

# numpy 2.x compatibility aliases for original grasp.py
if not hasattr(np, "int"):
    np.int = int
if not hasattr(np, "float"):
    np.float = float
if not hasattr(np, "bool"):
    np.bool = bool

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT_DIR)

from utils.dataset_processing.grasp import Grasp  # noqa: E402

FINETUNED_V2_MODEL = os.path.join(
    ROOT_DIR, "trained-models", "finetuned",
    "261231_1541_cube_cylinder_v2", "epoch_19_iou_0.72")
CORNELL_FALLBACK_MODEL = os.path.join(
    ROOT_DIR, "trained-models",
    "cornell-randsplit-rgbd-grconvnet3-drop1-ch32", "epoch_19_iou_0.98")
DEFAULT_MODEL = FINETUNED_V2_MODEL if os.path.exists(FINETUNED_V2_MODEL) else CORNELL_FALLBACK_MODEL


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


def wrap_angle_deg(angle_deg):
    """Normalize an antipodal grasp angle into [-90.0, 90.0) deg."""
    return ((float(angle_deg) + 90.0) % 180.0) - 90.0


def angle_diff_deg(a, b):
    """Signed shortest difference a - b modulo 180 deg, in [-90.0, 90.0) deg."""
    return ((float(a) - float(b) + 90.0) % 180.0) - 90.0


def parse_args():
    p = argparse.ArgumentParser(description="YOLO-guided GR-ConvNet grasp angle")
    p.add_argument("--model", default=DEFAULT_MODEL, help="Path to GR-ConvNet saved model or directory")
    p.add_argument("--input-size", type=int, default=224)
    p.add_argument("--min-roi-size", type=int, default=224,
                   help="Minimum square ROI side in native camera pixels (224 matches Cornell training scale)")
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
    p.add_argument("--symmetric-classes", default="1",
                   help="Comma separated YOLO class ids with 4-fold (90-deg) grasp symmetry (e.g. 1=cube)")
    p.add_argument("--box-pad", type=float, default=0.45,
                   help="Extra context padding around the YOLO box as a fraction of box size")
    p.add_argument("--q-thresh", type=float, default=0.25,
                   help="Minimum grasp quality inside target box to accept prediction")
    p.add_argument("--no-geo-assist", action="store_true",
                   help="Disable RGB-D foreground contour short-axis refinement for elongated objects")
    p.add_argument("--elongated-aspect", type=float, default=1.32,
                   help="Foreground minAreaRect aspect ratio above which short-axis geometry refines CNN angle")
    p.add_argument("--switch-frames", type=int, default=4,
                   help="Consecutive consistent frames required before accepting a >45 deg angle jump")
    p.add_argument("--hold-time", type=float, default=0.8,
                   help="Seconds to retain a track when detections briefly drop")
    p.add_argument("--pose-yaw-sign", type=int, default=-1, choices=(-1, 1),
                   help="Sign mapping image CCW theta -> camera_color_optical_frame +Z yaw (-1 aligns +X with opening axis)")
    p.add_argument("--infer-hz", type=float, default=10.0)
    p.add_argument("--smooth-alpha", type=float, default=0.70,
                   help="EMA weight on history for double-angle vector smoothing (0=off, 0.95=very stable)")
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
                "setInterval(function(){v.src='/snapshot.jpg?t='+Date.now();},200);"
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
    """Double-angle (cos 2*theta, sin 2*theta) smoothed grasp state in [-90, 90) deg."""
    def __init__(self, cls_id, box, angle_deg, center, z_m, width_m, width_px, score, now):
        self.cls_id = cls_id
        self.box = [float(v) for v in box]
        ang = wrap_angle_deg(angle_deg)
        rad2 = 2.0 * math.radians(ang)
        self.u_cos = math.cos(rad2)
        self.u_sin = math.sin(rad2)
        self.angle_deg = ang
        self.center = (float(center[0]), float(center[1]))
        self.z_m = float(z_m)
        self.width_m = float(width_m)
        self.width_px = float(width_px)
        self.score = float(score)
        self.last_seen = now
        self.pending_angle = None
        self.pending_count = 0

    def blend_angle(self, new_angle_deg, alpha):
        rad2 = 2.0 * math.radians(wrap_angle_deg(new_angle_deg))
        nc, ns = math.cos(rad2), math.sin(rad2)
        uc = alpha * self.u_cos + (1.0 - alpha) * nc
        us = alpha * self.u_sin + (1.0 - alpha) * ns
        norm = math.hypot(uc, us)
        if norm > 1e-6:
            self.u_cos, self.u_sin = uc / norm, us / norm
        else:
            self.u_cos, self.u_sin = nc, ns
        self.angle_deg = wrap_angle_deg(0.5 * math.degrees(math.atan2(self.u_sin, self.u_cos)))

    def snap_angle(self, new_angle_deg):
        ang = wrap_angle_deg(new_angle_deg)
        rad2 = 2.0 * math.radians(ang)
        self.u_cos = math.cos(rad2)
        self.u_sin = math.sin(rad2)
        self.angle_deg = ang


def draw_label(vis, text, tx, ty, color, scale=0.5):
    """Single-pass text over a translucent dark strip (no ghosting, border-safe)."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    thick = 1
    (tw, th), baseline = cv2.getTextSize(text, font, scale, thick)
    pad = 3
    h, w = vis.shape[:2]
    tx = int(np.clip(tx, pad, max(pad, w - tw - pad - 1)))
    ty = int(np.clip(ty, th + pad, max(th + pad, h - baseline - pad - 1)))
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
        self.det_stamp = 0.0
        self.last_elapsed = 0.0
        self.last_stream_time = 0.0
        self.tracks = []
        self.track_lock = threading.Lock()
        self._stop = threading.Event()

        self.grasp_classes = set(
            int(tok.strip()) for tok in args.grasp_classes.split(",") if tok.strip()
        )
        self.symmetric_classes = set(
            int(tok.strip()) for tok in args.symmetric_classes.split(",") if tok.strip()
        )
        rospy.loginfo("Graspable YOLO class ids: %s | 4-fold symmetric: %s",
                      sorted(self.grasp_classes), sorted(self.symmetric_classes))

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
            self.det_stamp = time.monotonic()
            w, h = int(payload.get("width", 0)), int(payload.get("height", 0))
            if w > 0 and h > 0:
                self.det_size = (w, h)
        except Exception as exc:
            rospy.logwarn_throttle(2.0, "bad detection JSON: %s", exc)

    def get_scaled_detections(self, img_w, img_h, now):
        """Return active detections scaled to (img_w, img_h); empty if detection stream stalled."""
        if now - self.det_stamp > max(self.args.hold_time * 1.5, 1.2):
            return []
        raw = list(self.detections)
        dw, dh = self.det_size
        if dw <= 0 or dh <= 0 or (dw == img_w and dh == img_h):
            return raw
        sx, sy = float(img_w) / float(dw), float(img_h) / float(dh)
        scaled = []
        for d in raw:
            nd = dict(d)
            if "bbox" in d and len(d["bbox"]) == 4:
                x1, y1, x2, y2 = [float(v) for v in d["bbox"]]
                nd["bbox"] = [x1 * sx, y1 * sy, x2 * sx, y2 * sy]
            if isinstance(d.get("poly"), list):
                nd["poly"] = [[float(p[0]) * sx, float(p[1]) * sy] for p in d["poly"]]
            scaled.append(nd)
        return scaled

    # ---------------- RGB-D preprocessing & geometric cue ----------------
    def clean_depth_crop(self, dep_crop):
        """Inpaint invalid/IR-shadow depth holes AT NATIVE RESOLUTION before any resize."""
        dep_f = dep_crop.astype(np.float32, copy=True)
        valid = (dep_f >= self.args.min_depth) & (dep_f <= self.args.max_depth)
        if not valid.any():
            return np.zeros_like(dep_f)
        if valid.all():
            return dep_f
        invalid_mask = (~valid).astype(np.uint8)
        if invalid_mask.mean() < 0.85:
            scale = float(np.abs(dep_f[valid]).max())
            if scale > 1e-6:
                # Pad 1px border so cv2.inpaint handles boundary holes cleanly
                padded = cv2.copyMakeBorder(dep_f / scale, 1, 1, 1, 1, cv2.BORDER_REPLICATE)
                pmask = cv2.copyMakeBorder(invalid_mask, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
                filled = cv2.inpaint(padded.astype(np.float32), pmask, 3, cv2.INPAINT_NS)
                return (filled[1:-1, 1:-1] * scale).astype(np.float32)
        med = float(np.median(dep_f[valid]))
        return np.where(valid, dep_f, med).astype(np.float32)

    def extract_square_roi(self, bgr, depth_m, cx, cy, side):
        """Extract an exact side x side square ROI around (cx, cy) with border replication."""
        h, w = depth_m.shape
        rx0 = int(round(cx - side / 2.0))
        ry0 = int(round(cy - side / 2.0))
        rx1 = rx0 + side
        ry1 = ry0 + side

        pad_l = max(0, -rx0)
        pad_t = max(0, -ry0)
        pad_r = max(0, rx1 - w)
        pad_b = max(0, ry1 - h)

        sx0, sy0 = max(0, rx0), max(0, ry0)
        sx1, sy1 = min(w, rx1), min(h, ry1)
        if sx1 - sx0 < 4 or sy1 - sy0 < 4:
            return None

        bgr_crop = bgr[sy0:sy1, sx0:sx1]
        dep_crop = self.clean_depth_crop(depth_m[sy0:sy1, sx0:sx1])

        if pad_l or pad_t or pad_r or pad_b:
            bgr_crop = cv2.copyMakeBorder(bgr_crop, pad_t, pad_b, pad_l, pad_r, cv2.BORDER_REPLICATE)
            dep_crop = cv2.copyMakeBorder(dep_crop, pad_t, pad_b, pad_l, pad_r, cv2.BORDER_REPLICATE)

        return bgr_crop, dep_crop, rx0, ry0

    def prepare_tensor(self, bgr_square, dep_square):
        """Normalize square RGB-D patch into (1, 4, size, size) tensor matching Cornell training."""
        size = self.args.input_size
        rgb_roi = cv2.cvtColor(bgr_square, cv2.COLOR_BGR2RGB)
        if rgb_roi.shape[0] != size or rgb_roi.shape[1] != size:
            rgb = cv2.resize(rgb_roi, (size, size), interpolation=cv2.INTER_LINEAR)
            dep = cv2.resize(dep_square, (size, size), interpolation=cv2.INTER_LINEAR)
        else:
            rgb = rgb_roi
            dep = dep_square

        rgb_f = rgb.astype(np.float32) / 255.0
        rgb_f -= rgb_f.mean()

        dep_f = dep.astype(np.float32)
        if self.args.depth_norm == "train":
            dep_f = np.clip(dep_f - dep_f.mean(), -1.0, 1.0)
        else:
            dep_f = dep_f / 255.0
            dep_f -= dep_f.mean()

        x = np.concatenate((dep_f[None, :, :], rgb_f.transpose(2, 0, 1)), axis=0)
        return torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)).unsqueeze(0).to(self.device)

    def estimate_foreground_geometry(self, bgr, det):
        """
        Estimate foreground contour aspect ratio, circularity, short-axis grasp angle (rad),
        and minor-axis width (px) inside the YOLO box for elongated/cylindrical objects.
        Returns dict or None.
        """
        h, w = bgr.shape[:2]
        x1, y1, x2, y2 = [float(v) for v in det["bbox"]]
        bw, bh = x2 - x1, y2 - y1
        if bw < 14 or bh < 14:
            return None

        # Prefer instance segmentation polygon when provided by a YOLO-seg model
        poly = det.get("poly")
        if isinstance(poly, list) and len(poly) >= 4:
            pts = np.asarray(poly, dtype=np.float32)
            if pts.ndim == 2 and pts.shape[1] == 2:
                rect = cv2.minAreaRect(pts)
                area = float(cv2.contourArea(pts))
                perim = float(cv2.arcLength(pts, True))
                return self._rect_to_geo(rect, area, perim)

        # Fallback: LAB color contrast against outer margin ring around the YOLO box
        pad = 0.15
        px0 = max(0, int(round(x1 - pad * bw)))
        py0 = max(0, int(round(y1 - pad * bh)))
        px1 = min(w, int(round(x2 + pad * bw)))
        py1 = min(h, int(round(y2 + pad * bh)))
        if px1 - px0 < 16 or py1 - py0 < 16:
            return None

        patch_lab = cv2.cvtColor(bgr[py0:py1, px0:px1], cv2.COLOR_BGR2LAB).astype(np.float32)
        ph, pw = patch_lab.shape[:2]
        ring = np.zeros((ph, pw), dtype=bool)
        b_thick = max(2, int(round(0.10 * min(ph, pw))))
        ring[:b_thick, :] = True
        ring[-b_thick:, :] = True
        ring[:, :b_thick] = True
        ring[:, -b_thick:] = True
        bg_lab = np.median(patch_lab[ring], axis=0)

        dist = np.linalg.norm(patch_lab - bg_lab[None, None, :], axis=2)
        if dist.size < 64 or float(dist.max() - dist.min()) < 12.0:
            return None

        # Compute Otsu on the padded patch (which always contains both background ring and object,
        # even when an axis-aligned cylinder/bar fills ~98% of the tight YOLO bbox!)
        norm_u8 = np.clip((dist - dist.min()) / (dist.max() - dist.min() + 1e-6) * 255.0,
                          0, 255).astype(np.uint8)
        _, full_mask = cv2.threshold(norm_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        # Zero out background clutter outside a slightly padded YOLO bbox
        ix0 = int(np.clip(round(x1 - 0.04 * bw - px0), 0, pw - 1))
        iy0 = int(np.clip(round(y1 - 0.04 * bh - py0), 0, ph - 1))
        ix1 = int(np.clip(round(x2 + 0.04 * bw - px0), ix0 + 1, pw))
        iy1 = int(np.clip(round(y2 + 0.04 * bh - py0), iy0 + 1, ph))
        mask = np.zeros_like(full_mask)
        mask[iy0:iy1, ix0:ix1] = full_mask[iy0:iy1, ix0:ix1]

        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

        cnt_res = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        contours = cnt_res[0] if len(cnt_res) == 2 else cnt_res[1]
        if not contours:
            return None

        icx, icy = 0.5 * (ix0 + ix1), 0.5 * (iy0 + iy1)
        iw, ih = max(1, ix1 - ix0), max(1, iy1 - iy0)
        best_cnt = None
        best_score = -1.0
        box_area = float(iw * ih)
        for c in contours:
            area = float(cv2.contourArea(c))
            frac = area / max(1.0, box_area)
            if frac < 0.10:
                continue
            M = cv2.moments(c)
            if M["m00"] <= 1e-3:
                continue
            mx, my = M["m10"] / M["m00"], M["m01"] / M["m00"]
            cdist = math.hypot((mx - icx) / float(iw), (my - icy) / float(ih))
            sc = area * math.exp(-3.0 * cdist)
            if sc > best_score:
                best_score = sc
                best_cnt = c

        if best_cnt is None:
            return None
        pts_full = best_cnt.reshape(-1, 2).astype(np.float32) + np.array([[px0, py0]], dtype=np.float32)
        rect = cv2.minAreaRect(pts_full)
        area = float(cv2.contourArea(pts_full))
        perim = float(cv2.arcLength(pts_full, True))
        return self._rect_to_geo(rect, area, perim)

    @staticmethod
    def _rect_to_geo(rect, area, perim):
        corners = cv2.boxPoints(rect)
        edges = [corners[(i + 1) % 4] - corners[i] for i in range(4)]
        lens = [float(np.linalg.norm(e)) for e in edges]
        short_i = int(np.argmin(lens))
        short_px = max(lens[short_i], 1.0)
        long_px = max(lens)
        if short_px < 6.0:
            return None
        e = edges[short_i]
        # Image plane angle: positive = counter-clockwise from +u (so use -dy)
        short_angle_rad = 0.5 * math.atan2(
            2.0 * (-e[1]) * e[0], e[0] * e[0] - (-e[1]) * (-e[1])
        ) if False else math.atan2(-float(e[1]), float(e[0]))
        short_angle_rad = math.radians(wrap_angle_deg(math.degrees(short_angle_rad)))
        circularity = (4.0 * math.pi * area / (perim * perim)) if perim > 1e-3 else 0.0
        return {
            "center": (float(rect[0][0]), float(rect[0][1])),
            "short_px": short_px,
            "long_px": long_px,
            "aspect": long_px / short_px,
            "circularity": circularity,
            "short_angle_rad": short_angle_rad,
        }

    # ---------------- GR-ConvNet inference on a square ROI ----------------
    def predict_roi(self, bgr, depth_m, det):
        """Return (angle_deg, center_uv, width_px_full, quality) or None."""
        cls_id = int(det["cls"])
        x1, y1, x2, y2 = [float(v) for v in det["bbox"]]
        bw, bh = x2 - x1, y2 - y1
        if bw < 6 or bh < 6:
            return None

        cx, cy = (x1 + x2) * 0.5, (y1 + y2) * 0.5
        side = int(round(max(float(self.args.min_roi_size),
                             max(bw, bh) * (1.0 + 2.0 * self.args.box_pad))))

        roi_data = self.extract_square_roi(bgr, depth_m, cx, cy, side)
        if roi_data is None:
            return None
        bgr_sq, dep_sq, rx0, ry0 = roi_data

        xt = self.prepare_tensor(bgr_sq, dep_sq)
        with torch.no_grad():
            pred = self.net.predict(xt)

        size = self.args.input_size
        q_raw = pred["pos"].detach().cpu().numpy().squeeze()
        cos_raw = pred["cos"].detach().cpu().numpy().squeeze()
        sin_raw = pred["sin"].detach().cpu().numpy().squeeze()
        wid_raw = pred["width"].detach().cpu().numpy().squeeze() * (0.5 * float(size))

        # Quality-weighted smoothing on (cos 2*theta, sin 2*theta) BEFORE atan2
        q_img = gaussian(q_raw, 2.0, preserve_range=True)
        w_q = np.clip(q_raw, 0.05, None)
        w_den = gaussian(w_q, 2.0, preserve_range=True) + 1e-6
        cos_s = gaussian(cos_raw * w_q, 2.0, preserve_range=True) / w_den
        sin_s = gaussian(sin_raw * w_q, 2.0, preserve_range=True) / w_den
        width_img = gaussian(wid_raw, 1.0, preserve_range=True)

        # Restrict peak search strictly inside the target YOLO bbox in 224-coords
        scale_to_net = float(size) / float(side)
        margin_x = 0.05 * bw if bw > 20 else 0.0
        margin_y = 0.05 * bh if bh > 20 else 0.0
        bx0 = int(np.clip(math.floor((x1 + margin_x - rx0) * scale_to_net), 0, size - 1))
        by0 = int(np.clip(math.floor((y1 + margin_y - ry0) * scale_to_net), 0, size - 1))
        bx1 = int(np.clip(math.ceil((x2 - margin_x - rx0) * scale_to_net), bx0 + 1, size))
        by1 = int(np.clip(math.ceil((y2 - margin_y - ry0) * scale_to_net), by0 + 1, size))

        mask = np.zeros_like(q_img)
        poly = det.get("poly")
        if isinstance(poly, list) and len(poly) >= 3:
            pts_net = np.asarray([[(p[0] - rx0) * scale_to_net, (p[1] - ry0) * scale_to_net]
                                  for p in poly], dtype=np.int32)
            cv2.fillPoly(mask, [pts_net], 1.0)
        if mask.max() <= 0.0:
            mask[by0:by1, bx0:bx1] = 1.0

        yy, xx = np.ogrid[:size, :size]
        bcx, bcy = 0.5 * (bx0 + bx1), 0.5 * (by0 + by1)
        sig_x = max(4.0, 0.45 * (bx1 - bx0))
        sig_y = max(4.0, 0.45 * (by1 - by0))
        center_prior = np.exp(-0.5 * (((xx - bcx) / sig_x) ** 2 + ((yy - bcy) / sig_y) ** 2))

        scored_q = q_img * mask * (0.72 + 0.28 * center_prior)
        gy, gx = np.unravel_index(int(np.argmax(scored_q)), scored_q.shape)
        quality = float(q_img[gy, gx])

        geo = None
        if not self.args.no_geo_assist and cls_id not in self.symmetric_classes:
            geo = self.estimate_foreground_geometry(bgr, det)

        eff_thresh = self.args.q_thresh * (0.5 if geo is not None else 1.0)
        if quality < eff_thresh:
            return None

        # Quality-squared weighted pooling of (cos 2*theta, sin 2*theta) in 5x5 neighborhood
        r0, r1 = max(by0, gy - 2), min(by1, gy + 3)
        c0, c1 = max(bx0, gx - 2), min(bx1, gx + 3)
        pw = np.clip(q_img[r0:r1, c0:c1], 1e-3, None) ** 2
        m_cos = float((cos_s[r0:r1, c0:c1] * pw).sum() / pw.sum())
        m_sin = float((sin_s[r0:r1, c0:c1] * pw).sum() / pw.sum())

        scale_to_full = float(side) / float(size)
        u = rx0 + (float(gx) + 0.5) * scale_to_full
        v = ry0 + (float(gy) + 0.5) * scale_to_full
        w_px_full = float(width_img[gy, gx]) * scale_to_full

        # Optional RGB-D contour geometry fusion for elongated targets (e.g. lying cylinders)
        if geo is not None:
            if geo["aspect"] >= self.args.elongated_aspect:
                g_rad2 = 2.0 * geo["short_angle_rad"]
                w_geo = float(np.clip((geo["aspect"] - 1.20) * 1.6, 0.4, 2.5))
                m_cos += w_geo * math.cos(g_rad2)
                m_sin += w_geo * math.sin(g_rad2)
                # Tighten gripper opening width to ~1.35x object minor width
                w_px_full = 0.5 * w_px_full + 0.5 * (geo["short_px"] * 1.35)
            elif geo["aspect"] < 1.15 and geo["circularity"] > 0.72:
                # Standing upright cylinder (circular top view): gentle neutral-wrist prior
                m_cos = 0.65 * m_cos + 0.35 * 1.0
                m_sin = 0.65 * m_sin

        angle_rad = 0.5 * math.atan2(m_sin, m_cos)
        angle_deg = wrap_angle_deg(math.degrees(angle_rad))
        w_px_full = float(np.clip(w_px_full, 18.0, max(bw, bh) * 1.65))
        return angle_deg, (u, v), w_px_full, quality

    # ---------------- track / smoothing ----------------
    def update_tracks(self, detections, results, now):
        """results: {det_index: (angle_deg, center, z_m, width_m, width_px, q)}"""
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
            limit = max(60.0, 0.75 * max(x2 - x1, y2 - y1))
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
            if di not in results:
                continue
            ang, center, z_m, width_m, width_px, q = results[di]
            tr.last_seen = now
            tr.score = q
            tr.center = (alpha * tr.center[0] + (1.0 - alpha) * center[0],
                         alpha * tr.center[1] + (1.0 - alpha) * center[1])
            if z_m > 0.0:
                tr.z_m = (alpha * tr.z_m + (1.0 - alpha) * z_m) if tr.z_m > 0.0 else z_m
            if width_m > 0.0:
                tr.width_m = (alpha * tr.width_m + (1.0 - alpha) * width_m) if tr.width_m > 0.0 else width_m
            tr.width_px = alpha * tr.width_px + (1.0 - alpha) * width_px

            # 4-fold symmetric object (cube): pick whichever orthogonal face pair {ang, ang+90}
            # is closest to current tracked angle so it never jumps 90 deg or averages across corners!
            if tr.cls_id in self.symmetric_classes:
                alt = wrap_angle_deg(ang + 90.0)
                if abs(angle_diff_deg(alt, tr.angle_deg)) < abs(angle_diff_deg(ang, tr.angle_deg)):
                    ang = alt
                tr.blend_angle(ang, alpha)
                tr.pending_angle = None
                tr.pending_count = 0
            else:
                diff = abs(angle_diff_deg(ang, tr.angle_deg))
                if diff <= 42.0:
                    tr.blend_angle(ang, alpha)
                    tr.pending_angle = None
                    tr.pending_count = 0
                else:
                    # Hysteresis for large orientation switches on asymmetric/elongated objects:
                    # confirm over switch_frames before snapping (never average through the middle!)
                    if tr.pending_angle is not None and abs(angle_diff_deg(ang, tr.pending_angle)) <= 25.0:
                        tr.pending_count += 1
                        p_rad2 = 2.0 * math.radians(tr.pending_angle)
                        n_rad2 = 2.0 * math.radians(ang)
                        pc = 0.5 * math.cos(p_rad2) + 0.5 * math.cos(n_rad2)
                        ps = 0.5 * math.sin(p_rad2) + 0.5 * math.sin(n_rad2)
                        tr.pending_angle = wrap_angle_deg(0.5 * math.degrees(math.atan2(ps, pc)))
                    else:
                        tr.pending_angle = ang
                        tr.pending_count = 1
                    if tr.pending_count >= max(1, self.args.switch_frames):
                        tr.snap_angle(tr.pending_angle)
                        tr.pending_angle = None
                        tr.pending_count = 0

        for di, (ang, center, z_m, width_m, width_px, q) in results.items():
            if di in paired or di >= len(detections):
                continue
            det = detections[di]
            try:
                cls_id = int(det["cls"])
            except Exception:
                continue
            if cls_id not in self.grasp_classes:
                continue
            # For a newly detected 4-fold symmetric cube, pick the orthogonal face pair in [-45, 45)
            # closest to neutral wrist 0 deg to minimize robot wrist rotation.
            if cls_id in self.symmetric_classes:
                alt = wrap_angle_deg(ang + 90.0)
                if abs(alt) < abs(ang):
                    ang = alt
            self.tracks.append(
                GraspTrack(cls_id, det["bbox"], ang, center, z_m, width_m, width_px, q, now)
            )

        self.tracks = [t for t in self.tracks if now - t.last_seen <= self.args.hold_time]

    # ---------------- inference loop ----------------
    def sample_patch_depth(self, depth_m, u, v, bbox=None):
        """Robust depth sampling around (u, v) with fallback to interior box foreground."""
        h, w = depth_m.shape
        ui, vi = int(round(u)), int(round(v))
        patch = depth_m[max(0, vi - 4):min(h, vi + 5), max(0, ui - 4):min(w, ui + 5)]
        valid = patch[(patch >= self.args.min_depth) & (patch <= self.args.max_depth)]
        if len(valid) >= 3:
            return float(np.median(valid))
        if bbox is not None:
            x1, y1, x2, y2 = [int(round(float(val))) for val in bbox]
            sub = depth_m[max(0, y1):min(h, y2), max(0, x1):min(w, x2)]
            sv = sub[(sub >= self.args.min_depth) & (sub <= self.args.max_depth)]
            if len(sv) >= 5:
                return float(np.percentile(sv, 25))
        return 0.0

    def run_inference(self):
        color_msg, depth_msg, info_msg = self.color_msg, self.depth_msg, self.info_msg
        if color_msg is None or depth_msg is None:
            return

        now = time.monotonic()
        fx = fy = cx = cy = 0.0
        if info_msg is not None:
            fx, fy, cx, cy = info_msg.K[0], info_msg.K[4], info_msg.K[2], info_msg.K[5]

        img_w, img_h = int(color_msg.width), int(color_msg.height)
        dets = self.get_scaled_detections(img_w, img_h, now)
        has_target = any(int(d.get("cls", -1)) in self.grasp_classes for d in dets if "cls" in d)

        if not has_target:
            # Prune expired tracks and publish empty/remaining PoseArray so cleared scenes do not freeze!
            with self.track_lock:
                self.update_tracks([], {}, now)
                snapshot = [self._snapshot(t) for t in self.tracks]
            self.publish_poses(snapshot, color_msg.header, fx, fy, cx, cy)
            return

        try:
            bgr = image_msg_to_bgr(color_msg)
            depth_m = decode_depth(depth_msg, self.args.depth_scale)
        except Exception:
            rospy.logerr_throttle(5.0, "image/depth decode failed:\n%s", traceback.format_exc())
            return

        started = time.monotonic()
        results = {}
        for di, det in enumerate(dets):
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
            angle_deg, center, w_px_full, q = out
            z = self.sample_patch_depth(depth_m, center[0], center[1], det.get("bbox"))
            width_m = (w_px_full * z / fx) if (fx > 0 and z > 0) else 0.0
            results[di] = (angle_deg, center, z, width_m, w_px_full, q)

        elapsed = time.monotonic() - started
        now = time.monotonic()
        with self.track_lock:
            self.update_tracks(dets, results, now)
            snapshot = [self._snapshot(t) for t in self.tracks]
        self.last_elapsed = elapsed
        self.publish_poses(snapshot, color_msg.header, fx, fy, cx, cy)
        rospy.loginfo_throttle(1.0, "GR-ConvNet targets=%d grasped=%d %.0fms",
                               len(dets), len(results), elapsed * 1000)

    @staticmethod
    def _snapshot(track):
        return {
            "cls": track.cls_id, "angle_deg": track.angle_deg,
            "center": track.center, "z_m": track.z_m,
            "width_m": track.width_m, "width_px": track.width_px,
            "score": track.score, "box": track.box,
        }

    def publish_poses(self, tracks, header, fx, fy, cx, cy):
        msg = PoseArray()
        if header is not None:
            msg.header.stamp = header.stamp
            msg.header.frame_id = header.frame_id
        yaw_sign = float(self.args.pose_yaw_sign)
        for t in tracks:
            u, v = t["center"]
            z = float(t["z_m"])
            pose = Pose()
            if fx > 0 and fy > 0 and z > 0:
                pose.position.x = (u - cx) * z / fx
                pose.position.y = (v - cy) * z / fy
                pose.position.z = z
            # Image theta > 0 is CCW from +u (right), i.e. opening vector (+cos theta, -sin theta, 0)
            # in camera_color_optical_frame (+X right, +Y down, +Z forward) -> yaw = -theta around +Z.
            yaw_rad = yaw_sign * math.radians(t["angle_deg"])
            quat = Rotation.from_euler("z", yaw_rad).as_quat()
            pose.orientation.x, pose.orientation.y = quat[0], quat[1]
            pose.orientation.z, pose.orientation.w = quat[2], quat[3]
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
            ang = t["angle_deg"]
            u, v = t["center"]
            w_px = float(np.clip(t["width_px"], 20.0, 220.0))
            g = Grasp(np.array([v, u]), math.radians(ang), w_px, w_px / 2.0)
            pts = g.as_gr.points  # 4x2 as (row, col): (p0->p1) & (p3->p2) = opening; (p0->p3) & (p1->p2) = fingers
            poly = np.array([[int(round(p[1])), int(round(p[0]))] for p in pts], dtype=np.int32)
            open_color = (255, 255, 0)    # cyan: opening direction
            finger_color = (0, 140, 255)  # orange: parallel gripper jaws/fingers
            cv2.line(vis, tuple(poly[0]), tuple(poly[1]), open_color, 2, cv2.LINE_AA)
            cv2.line(vis, tuple(poly[2]), tuple(poly[3]), open_color, 2, cv2.LINE_AA)
            cv2.line(vis, tuple(poly[0]), tuple(poly[3]), finger_color, 3, cv2.LINE_AA)
            cv2.line(vis, tuple(poly[1]), tuple(poly[2]), finger_color, 3, cv2.LINE_AA)
            cv2.circle(vis, (int(round(u)), int(round(v))), 3, open_color, -1)

            w_mm = t["width_m"] * 1000.0
            w_str = "w=%.0fmm" % w_mm if w_mm > 1.0 else "w=--"
            text = "theta=%+.1fdeg  %s  q=%.2f" % (ang, w_str, t["score"])
            tx, ty = int(u) + 8, max(int(v) - 10, 32)
            draw_label(vis, text, tx, ty, open_color, scale=0.5)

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
            now = time.monotonic()
            dets = self.get_scaled_detections(bgr.shape[1], bgr.shape[0], now)
            with self.track_lock:
                tracks = [self._snapshot(t) for t in self.tracks if now - t.last_seen <= self.args.hold_time]
            vis = self.draw_overlay(bgr.copy(), dets, tracks, self.last_elapsed)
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
