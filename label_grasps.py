#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
label_grasps.py
---------------
Interactive PyQt5 tool to annotate grasp rectangles on a Cornell-format RGB-D
dataset collected by collect_grasp_data.py.

How to label (the key concept):
    A grasp rectangle's LONG axis is the gripper opening direction (the two
    fingers close along this axis). Simply drag a line along the direction the
    gripper should approach/close: press at one end, release at the other end.
    The tool builds the exact Cornell 4-corner rectangle via Grasp.as_gr so it
    is 100% consistent with GR-ConvNet training and inference.

Output per sample <stem>cpos.txt (same dir as <stem>r.png / <stem>d.tiff):
    one grasp rectangle = 4 lines of "x y" (pixel col, row), repeated for
    multiple grasps. This is exactly what GraspRectangles.load_from_cornell_file
    expects.

Controls:
    drag left mouse : draw a grasp rectangle (long axis = drag direction)
    S               : add orthogonal (+90 deg) grasp partner for last rectangle (for square cubes)
    A / Left        : previous image
    D / Right       : next image
    Z               : undo last grasp on this image
    C               : clear all grasps on this image
    Q / Esc         : quit (all changes are saved automatically)

Run:
    DISPLAY=:0 /home/zf/anaconda3/envs/yolov8-gpu/bin/python label_grasps.py \
        /home/zf/grasp_dataset/cube
"""

import glob
import os
import sys

import cv2
import imageio.v2 as imageio
import numpy as np
from PyQt5.QtCore import Qt
from PyQt5.QtGui import QImage, QPixmap
from PyQt5.QtWidgets import QApplication, QLabel, QMainWindow, QStatusBar

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
from utils.dataset_processing.grasp import Grasp  # noqa: E402

if not hasattr(np, "int"):
    np.int = int
if not hasattr(np, "float"):
    np.float = float


def load_grasps(cpos_path):
    """Read Cornell cpos.txt -> list of (center, angle, length, width) tuples."""
    if not os.path.isfile(cpos_path):
        return []
    grasps = []
    with open(cpos_path) as f:
        lines = [l.strip() for l in f if l.strip()]
    for i in range(0, len(lines) - 3, 4):
        try:
            pts = []
            ok = True
            for k in range(4):
                x, y = lines[i + k].split()
                pts.append([float(y), float(x)])  # [row, col]
            pts = np.array(pts)
        except ValueError:
            ok = False
        if not ok:
            continue
        # Derive Grasp params from the 4 corners (long axis = p0->p1)
        dx = pts[1, 1] - pts[0, 1]
        dy = pts[1, 0] - pts[0, 0]
        length = float(np.hypot(dx, dy))
        if length < 1e-3:
            continue
        angle = float((np.arctan2(-dy, dx) + np.pi / 2) % np.pi - np.pi / 2)
        center = pts.mean(axis=0)
        grasps.append((center, angle, length, length / 2.0))
    return grasps


def save_grasps(cpos_path, grasps):
    """Write list of (center, angle, length, width) -> Cornell cpos.txt."""
    with open(cpos_path, "w") as f:
        for center, angle, length, width in grasps:
            g = Grasp(np.array(center), angle, length, width)
            pts = g.as_gr.points  # 4x2 [row, col]
            for p in pts:
                f.write("%.1f %.1f\n" % (p[1], p[0]))  # "x y"


def grasp_to_poly(center, angle, length, width):
    """Return Nx2 [x, y] polygon for drawing."""
    g = Grasp(np.array(center), angle, length, width)
    pts = g.as_gr.points
    return np.array([[p[1], p[0]] for p in pts], dtype=np.int32)


class Canvas(QLabel):
    def __init__(self, parent):
        super().__init__(parent)
        self.setAlignment(Qt.AlignCenter)
        self.setMinimumSize(640, 480)
        self.drag_start = None
        self.drag_start_orig = None
        self.drag_now = None

    def mousePressEvent(self, ev):
        if ev.button() == Qt.LeftButton:
            self.drag_start = self._to_image(ev.pos())
            self.drag_start_orig = self.drag_start
            self.drag_now = self.drag_start

    def mouseMoveEvent(self, ev):
        if self.drag_start is not None:
            self.drag_now = self._to_image(ev.pos())
            self.parent().redraw()

    def mouseReleaseEvent(self, ev):
        if ev.button() == Qt.LeftButton and self.drag_start is not None:
            end = self._to_image(ev.pos())
            a = self.drag_start_orig
            self.drag_start = None
            self.drag_start_orig = None
            self.drag_now = None
            self.parent().add_grasp_from_drag(a, end)

    def _to_image(self, pos):
        """Map widget pixel -> image pixel accounting for scaled display."""
        parent = self.parent()
        if parent.rgb is None:
            return None
        h, w = parent.rgb.shape[:2]
        sw, sh = parent.scale
        ox, oy = parent.offset
        x = (pos.x() - ox) / sw
        y = (pos.y() - oy) / sh
        return (float(np.clip(x, 0, w - 1)), float(np.clip(y, 0, h - 1)))


class Labeler(QMainWindow):
    def __init__(self, session_dir):
        super().__init__()
        self.session_dir = session_dir
        rgb_files = glob.glob(os.path.join(session_dir, "*r.png"))
        rgb_files.sort()
        self.files = rgb_files
        if not self.files:
            raise RuntimeError("no *r.png found in " + session_dir)
        self.idx = 0
        self.grasps = []
        self.rgb = None
        self.scale = (1.0, 1.0)
        self.offset = (0, 0)
        self.canvas = Canvas(self)
        self.setCentralWidget(self.canvas)
        self.status = QStatusBar()
        self.setStatusBar(self.status)
        self.setWindowTitle("Grasp labeler - %s" % os.path.basename(session_dir))
        self.resize(1000, 780)
        self.load(0)

    def cpos_for(self, rgb_path):
        return rgb_path.replace("r.png", "cpos.txt")

    def load(self, idx):
        self.idx = int(np.clip(idx, 0, len(self.files) - 1))
        self.rgb = imageio.imread(self.files[self.idx])
        if self.rgb.ndim == 2:
            self.rgb = cv2.cvtColor(self.rgb, cv2.COLOR_GRAY2RGB)
        self.grasps = load_grasps(self.cpos_for(self.files[self.idx]))
        self.redraw()

    def redraw(self):
        vis = self.rgb.copy()
        for center, angle, length, width in self.grasps:
            poly = grasp_to_poly(center, angle, length, width)
            cv2.line(vis, tuple(poly[0]), tuple(poly[1]), (0, 255, 255), 2, cv2.LINE_AA)
            cv2.line(vis, tuple(poly[2]), tuple(poly[3]), (0, 255, 255), 2, cv2.LINE_AA)
            # Highlight the two parallel gripper finger plates in orange
            cv2.line(vis, tuple(poly[0]), tuple(poly[3]), (255, 140, 0), 3, cv2.LINE_AA)
            cv2.line(vis, tuple(poly[1]), tuple(poly[2]), (255, 140, 0), 3, cv2.LINE_AA)
            cv2.circle(vis, (int(center[1]), int(center[0])), 3, (0, 255, 255), -1)
        # preview active drag
        c = self.canvas
        if c.drag_start is not None and c.drag_now is not None:
            a, b = c.drag_start, c.drag_now
            dx, dy = b[0] - a[0], b[1] - a[1]
            length = float(np.hypot(dx, dy))
            if length > 5:
                ang = float(np.arctan2(-dy, dx))
                center = np.array([(a[1] + b[1]) / 2.0, (a[0] + b[0]) / 2.0])
                poly = grasp_to_poly(center, ang, length, length / 2.0)
                cv2.polylines(vis, [poly], True, (0, 255, 0), 2, cv2.LINE_AA)
                cv2.line(vis, (int(a[0]), int(a[1])), (int(b[0]), int(b[1])),
                         (255, 255, 0), 1, cv2.LINE_AA)
        # fit into widget
        cw, ch = self.canvas.width() - 8, self.canvas.height() - 8
        h, w = vis.shape[:2]
        s = min(cw / float(w), ch / float(h))
        sw, sh = int(w * s), int(h * s)
        self.scale = (s, s)
        self.offset = ((self.canvas.width() - sw) // 2, (self.canvas.height() - sh) // 2)
        disp = cv2.resize(vis, (sw, sh), interpolation=cv2.INTER_AREA)
        self._disp = disp  # keep buffer alive for QImage
        qimg = QImage(disp.data, sw, sh, sw * 3, QImage.Format_RGB888)
        self.canvas.setPixmap(QPixmap.fromImage(qimg))
        self.status.showMessage(
            "Image %d/%d  %s  |  grasps: %d  |  drag=grasp axis, S=+90deg cube pair, A/D=nav, Z=undo, C=clear, Q=quit"
            % (self.idx + 1, len(self.files), os.path.basename(self.files[self.idx]),
               len(self.grasps)))

    def add_grasp_from_drag(self, a, b):
        if a is None or b is None:
            return
        dx, dy = b[0] - a[0], b[1] - a[1]
        length = float(np.hypot(dx, dy))
        if length < 15:
            return
        ang = float(np.arctan2(-dy, dx))
        center = np.array([(a[1] + b[1]) / 2.0, (a[0] + b[0]) / 2.0])
        self.grasps.append((center, ang, length, length / 2.0))
        save_grasps(self.cpos_for(self.files[self.idx]), self.grasps)
        self.redraw()

    def keyPressEvent(self, ev):
        k = ev.key()
        if k in (Qt.Key_A, Qt.Key_Left):
            self.load(self.idx - 1)
        elif k in (Qt.Key_D, Qt.Key_Right):
            self.load(self.idx + 1)
        elif k == Qt.Key_S:
            if self.grasps:
                center, ang, length, width = self.grasps[-1]
                orth = float(((ang + np.pi / 2.0 + np.pi / 2.0) % np.pi) - np.pi / 2.0)
                self.grasps.append((center.copy(), orth, length, width))
                save_grasps(self.cpos_for(self.files[self.idx]), self.grasps)
                self.redraw()
        elif k == Qt.Key_Z:
            if self.grasps:
                self.grasps.pop()
                save_grasps(self.cpos_for(self.files[self.idx]), self.grasps)
                self.redraw()
        elif k == Qt.Key_C:
            self.grasps = []
            save_grasps(self.cpos_for(self.files[self.idx]), self.grasps)
            self.redraw()
        elif k in (Qt.Key_Q, Qt.Key_Escape):
            self.close()


def main():
    if len(sys.argv) < 2:
        print("Usage: label_grasps.py <session_dir>")
        sys.exit(1)
    session_dir = sys.argv[1]
    app = QApplication(sys.argv)
    win = Labeler(session_dir)
    win.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
