#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
collect_grasp_data.py
---------------------
Collect an RGB-D grasp dataset from the Orbbec deeyea camera in the exact
Cornell layout expected by utils/data/cornell_data.py:

    <out>/<session>/pcd0001r.png     RGB   (uint8, HxWx3)
                    pcd0001d.tiff    Depth (float32 meters, HxW)
                    pcd0001cpos.txt  Grasp rectangle labels (filled by label_grasps.py)

Depth is converted from 16UC1 (mm) to meters and invalid/zero pixels are
in-painted, matching utils.dataset_processing.generate_cornell_depth.

Run (yolov8-gpu env, roscore + deeyea camera running):
    source /opt/ros/noetic/setup.bash
    export PYTHONPATH=/opt/ros/noetic/lib/python3/dist-packages
    /home/zf/anaconda3/envs/yolov8-gpu/bin/python collect_grasp_data.py \
        --out /home/zf/grasp_dataset --session cube --auto --interval 0.6

Controls (manual mode, no --auto):
    Enter / s : save current frame
    q         : quit
Tips:
    - Place the object near the center, vary its rotation and position between shots.
    - With --require-yolo, only frames where YOLO sees one of --classes are saved,
      which avoids wasting empty frames. Keep yolo_detect_node.py running for that.
"""

import argparse
import json
import os
import sys
import threading
import time

import cv2
import imageio.v2 as imageio
import numpy as np
import rospy
from sensor_msgs.msg import Image
from std_msgs.msg import String

if not hasattr(np, "int"):
    np.int = int
if not hasattr(np, "float"):
    np.float = float


def parse_args():
    p = argparse.ArgumentParser(description="Collect Cornell-format RGB-D grasp data")
    p.add_argument("--out", default="/home/zf/grasp_dataset", help="Dataset root")
    p.add_argument("--session", default="cube", help="Sub-directory name (one per object/session)")
    p.add_argument("--color-topic", default="/camera/color/image_raw")
    p.add_argument("--depth-topic", default="/camera/depth/image_raw")
    p.add_argument("--detections-topic", default="/yolo_grasp/detections")
    p.add_argument("--depth-scale", type=float, default=0.001, help="16UC1 -> meters")
    p.add_argument("--min-depth", type=float, default=0.08)
    p.add_argument("--max-depth", type=float, default=2.0)
    p.add_argument("--auto", action="store_true", help="Auto-capture every --interval seconds")
    p.add_argument("--interval", type=float, default=0.6)
    p.add_argument("--require-yolo", action="store_true",
                   help="Only save when YOLO detects an object of --classes")
    p.add_argument("--classes", default="1,2", help="YOLO class ids to require (1=cube,2=cylinder)")
    p.add_argument("--max", type=int, default=300, help="Maximum number of samples")
    p.add_argument("--no-inpaint", action="store_true", help="Skip depth in-painting")
    return p.parse_args(rospy.myargv()[1:])


def image_msg_to_rgb(msg):
    h, w = int(msg.height), int(msg.width)
    data = np.frombuffer(msg.data, dtype=np.uint8)
    enc = (msg.encoding or "").lower()
    if enc.startswith("bgr"):
        return cv2.cvtColor(data.reshape(h, w, 3), cv2.COLOR_BGR2RGB)
    if enc.startswith("rgb"):
        return data.reshape(h, w, 3).copy()
    ch = int(msg.step) // w if w else 0
    if ch == 3:
        arr = data.reshape(h, w, 3)
        return arr if enc.startswith("rgb") else cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)
    return cv2.cvtColor(data.reshape(h, w), cv2.COLOR_GRAY2RGB)


def decode_depth_m(msg, scale):
    if msg.encoding in ("16UC1", "mono16"):
        dtype = np.dtype(">u2" if msg.is_bigendian else "<u2")
        rows = np.frombuffer(msg.data, dtype=dtype).reshape(msg.height, msg.step // 2)
        return rows[:, :msg.width].astype(np.float32) * scale
    if msg.encoding in ("32FC1",):
        dtype = np.dtype(">f4" if msg.is_bigendian else "<f4")
        rows = np.frombuffer(msg.data, dtype=dtype).reshape(msg.height, msg.step // 4)
        return rows[:, :msg.width].astype(np.float32)
    raise ValueError("unsupported depth encoding: %s" % msg.encoding)


def inpaint_depth(depth_m):
    """Fill zero / out-of-range depth like generate_cornell_depth does."""
    valid = (depth_m >= 0.08) & (depth_m <= 2.0)
    mask = (~valid).astype(np.uint8) * 255
    if not valid.any():
        return depth_m
    scale = np.abs(depth_m[valid]).max()
    if scale <= 0:
        return depth_m
    norm = (depth_m / scale).astype(np.float32)
    filled = cv2.inpaint(norm, mask, 3, cv2.INPAINT_NS)
    return (filled * scale).astype(np.float32)


class Collector(object):
    def __init__(self, args):
        self.args = args
        self.latest = {"color": None, "depth": None, "stamp": 0.0}
        self.yolo_hit = threading.Event()
        self.yolo_stamp = 0.0
        self.lock = threading.Lock()
        self.saved = 0

        self.session_dir = os.path.join(args.out, args.session)
        os.makedirs(self.session_dir, exist_ok=True)
        self.classes = set(int(x) for x in args.classes.split(",") if x.strip())

        rospy.Subscriber(args.color_topic, Image, self.on_color, queue_size=1, buff_size=2 ** 24)
        rospy.Subscriber(args.depth_topic, Image, self.on_depth, queue_size=1, buff_size=2 ** 24)
        if args.require_yolo:
            rospy.Subscriber(args.detections_topic, String, self.on_detections, queue_size=1)

        rospy.loginfo("Saving to %s", self.session_dir)
        rospy.loginfo("require_yolo=%s classes=%s auto=%s",
                      args.require_yolo, sorted(self.classes), args.auto)

    def on_color(self, msg):
        with self.lock:
            self.latest["color"] = msg
            self.latest["stamp"] = msg.header.stamp.to_sec()

    def on_depth(self, msg):
        with self.lock:
            self.latest["depth"] = msg

    def on_detections(self, msg):
        try:
            payload = json.loads(msg.data)
            hit = any(int(d.get("cls", -1)) in self.classes
                      for d in payload.get("detections", []))
            if hit:
                self.yolo_stamp = payload.get("stamp", time.time())
                self.yolo_hit.set()
        except Exception:
            pass

    def save_one(self):
        with self.lock:
            cmsg, dmsg, stamp = self.latest["color"], self.latest["depth"], self.latest["stamp"]
        if cmsg is None or dmsg is None:
            rospy.logwarn("waiting for color/depth...")
            return False
        # Make sure detection is roughly synced with this frame
        if self.args.require_yolo and (stamp - self.yolo_stamp) > 0.5:
            return False

        try:
            rgb = image_msg_to_rgb(cmsg)
            depth_m = decode_depth_m(dmsg, self.args.depth_scale)
        except Exception as exc:
            rospy.logerr("decode failed: %s", exc)
            return False
        if rgb.shape[:2] != depth_m.shape[:2]:
            rospy.logwarn("color/depth size mismatch %s vs %s, skipping",
                          rgb.shape[:2], depth_m.shape[:2])
            return False
        if not self.args.no_inpaint:
            depth_m = inpaint_depth(depth_m)

        idx = self.saved + 1
        stem = "pcd%04d" % idx
        rgb_path = os.path.join(self.session_dir, stem + "r.png")
        dep_path = os.path.join(self.session_dir, stem + "d.tiff")
        cpos_path = os.path.join(self.session_dir, stem + "cpos.txt")
        imageio.imwrite(rgb_path, rgb)
        imageio.imwrite(dep_path, depth_m.astype(np.float32))
        open(cpos_path, "w").close()  # empty; filled by label_grasps.py
        self.saved = idx
        rospy.loginfo("[%d] saved %s  depth[%.3f..%.3f]m", idx, stem,
                      float(depth_m.min()), float(depth_m.max()))
        return True

    def run(self):
        if self.args.auto:
            rate = rospy.Rate(20)
            next_t = time.monotonic()
            while not rospy.is_shutdown() and self.saved < self.args.max:
                now = time.monotonic()
                if now >= next_t:
                    if self.save_one():
                        next_t = now + self.args.interval
                    else:
                        next_t = now + 0.2
                rate.sleep()
        else:
            rospy.loginfo("Manual mode: press Enter to save, 'q' + Enter to quit")
            def stdin_loop():
                while not rospy.is_shutdown() and self.saved < self.args.max:
                    line = sys.stdin.readline().strip().lower()
                    if line == "q":
                        rospy.signal_shutdown("user quit")
                        break
                    self.save_one()
            threading.Thread(target=stdin_loop, daemon=True).start()
            rospy.spin()
        rospy.loginfo("Done. Collected %d samples in %s", self.saved, self.session_dir)


def main():
    args = parse_args()
    rospy.init_node("collect_grasp_data")
    Collector(args).run()


if __name__ == "__main__":
    main()
