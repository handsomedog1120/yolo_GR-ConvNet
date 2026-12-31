#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
finetune_network.py
-------------------
Fine-tune GR-ConvNet from the Cornell pretrained weights on a custom
Cornell-format RGB-D grasp dataset (collected by collect_grasp_data.py and
labeled by label_grasps.py).

Key improvements over naive fine-tuning:
  * Continuous [-180, 180) deg rotation augmentation (--no-continuous-rotate to
    disable) so the network learns full 360-deg grasp orientation even when raw
    samples were captured near axis-aligned orientations.
  * Foreground-masked angle & width supervision: cos(2*theta), sin(2*theta), and
    width losses are computed on positive grasp pixels (y_pos > 0.5) instead of
    forcing 98% background pixels to ang=0 (cos=1, sin=0 horizontal bias), plus
    a unit-norm regularizer keeping |(cos, sin)| away from (0, 0).
  * 4-fold symmetry-aware angle supervision (--symmetric-sessions, default
    "cube"): when a square/cubic object only has one of its two orthogonal face
    pairs labeled, per-sample sign alignment in 2*theta space prevents 0-deg vs
    90-deg human labels from cancelling (cos 2*theta, sin 2*theta) to zero.
  * Differential learning rates + mild weight anchor to pretrained weights so
    Cornell's general antipodal grasping skill (e.g. cylinders & unseen shapes)
    is preserved without catastrophic forgetting.
  * Deterministic multi-angle validation across [0, 15, 30, 45, 60, 75] deg
    rotations reporting both IoU@0.25 and median/mean angle error in degrees.

Run (yolov8-gpu env):
    /home/zf/anaconda3/envs/yolov8-gpu/bin/python finetune_network.py \
        --dataset-path /home/zf/grasp_dataset \
        --pretrained trained-models/cornell-randsplit-rgbd-grconvnet3-drop1-ch32/epoch_19_iou_0.98 \
        --epochs 25 --batches-per-epoch 40 --lr 1e-4 \
        --description cube_cylinder_v2
"""

import argparse
import copy
import datetime
import json
import logging
import math
import os
import random
import sys

import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim
import torch.utils.data

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

# NumPy 2.x compatibility aliases for original repo utilities.
if not hasattr(np, "int"):
    np.int = int
if not hasattr(np, "float"):
    np.float = float
if not hasattr(np, "bool"):
    np.bool = bool

from inference.post_process import post_process_output  # noqa: E402
from utils.data import get_dataset  # noqa: E402
from utils.dataset_processing import evaluation  # noqa: E402
from utils.dataset_processing.grasp import Grasp, GraspRectangles, detect_grasps  # noqa: E402

DEFAULT_PRETRAINED = os.path.join(
    ROOT, "trained-models",
    "cornell-randsplit-rgbd-grconvnet3-drop1-ch32", "epoch_19_iou_0.98")

VAL_ROTATIONS_DEG = (0.0, 15.0, 30.0, 45.0, 60.0, 75.0)


def parse_args():
    p = argparse.ArgumentParser(description="Fine-tune GR-ConvNet on a Cornell-format dataset")
    p.add_argument("--dataset", type=str, default="cornell", help='Dataset name ("cornell" or "jacquard")')
    p.add_argument("--dataset-path", type=str, required=True, help="Dataset root (contains session sub-dirs)")
    p.add_argument("--pretrained", type=str, default=DEFAULT_PRETRAINED, help="Pretrained GR-ConvNet model file")
    p.add_argument("--input-size", type=int, default=224)
    p.add_argument("--split", type=float, default=0.9, help="Fraction of data for training")
    p.add_argument("--ds-shuffle", action="store_true", default=True, help="Shuffle before split")
    p.add_argument("--no-continuous-rotate", action="store_true",
                   help="Fallback to discrete 90-deg rotations instead of continuous [-180, 180) deg")
    p.add_argument("--symmetric-sessions", type=str, default="cube",
                   help="Comma-separated session directory names with 4-fold (90-deg) grasp symmetry")
    p.add_argument("--anchor-weight", type=float, default=1e-4,
                   help="L2 anchor toward pretrained weights to preserve general object grasping")
    p.add_argument("--encoder-lr-scale", type=float, default=0.25,
                   help="Relative learning rate multiplier for early encoder layers")
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--epochs", type=int, default=25)
    p.add_argument("--batches-per-epoch", type=int, default=40)
    p.add_argument("--lr", type=float, default=1e-4, help="Base Adam/SGD learning rate")
    p.add_argument("--optim", type=str, default="adam", choices=("adam", "sgd"))
    p.add_argument("--iou-threshold", type=float, default=0.25)
    p.add_argument("--description", type=str, default="finetune")
    p.add_argument("--logdir", type=str, default=os.path.join(ROOT, "logs"))
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--cpu", action="store_true", help="Force CPU")
    return p.parse_args()


def build_sym_flags(dataset, sym_sessions):
    """Return boolean array marking samples from 4-fold symmetric sessions with single-axis labels."""
    flags = np.zeros(dataset.length, dtype=bool)
    for i, gf in enumerate(dataset.grasp_files):
        sess = os.path.basename(os.path.dirname(gf)).lower()
        if sess in sym_sessions:
            grs = GraspRectangles.load_from_cornell_file(gf)
            # Single-axis annotation on a 4-fold symmetric object has +-90 deg equivalence
            if len(grs.grs) == 1:
                flags[i] = True
    return flags


def augment_symmetric_gtbbs(gtbbs):
    """Add the orthogonal (+90 deg) partner rectangle for single-label 4-fold symmetric objects."""
    if len(gtbbs.grs) != 1:
        return gtbbs
    out = gtbbs.copy()
    g = gtbbs.grs[0].as_grasp
    orth = Grasp(g.center, g.angle + np.pi / 2.0, g.length, g.width).as_gr
    out.append(orth)
    return out


def compute_finetune_loss(net, xc, yc, sym_mask_batch, anchor_params=None, anchor_weight=0.0):
    """
    Foreground-masked grasp loss with 4-fold symmetry alignment and unit-circle regularization.
    """
    y_pos, y_cos, y_sin, y_width = yc
    pos_pred, cos_pred, sin_pred, width_pred = net(xc)

    # 1. Position quality loss across the full image (1 inside center third, 0 on background)
    # Up-weight positive pixels moderately because positive grasp area is only ~2-4% of 224x224.
    pos_weight = torch.where(y_pos > 0.5, torch.full_like(y_pos, 5.0), torch.ones_like(y_pos))
    p_loss = (F.smooth_l1_loss(pos_pred, y_pos, reduction="none") * pos_weight).mean()

    # 2. Masked angle & width loss on positive grasp pixels (eliminates background cos(0)=1 bias!)
    bsz = xc.shape[0]
    ang_losses = []
    wid_losses = []
    norm_losses = []

    for b in range(bsz):
        fg = y_pos[b] > 0.5
        if not fg.any():
            continue
        cp = cos_pred[b][fg]
        sp = sin_pred[b][fg]
        ct = y_cos[b][fg]
        st = y_sin[b][fg]
        wp = width_pred[b][fg]
        wt = y_width[b][fg]

        loss_plus = F.smooth_l1_loss(cp, ct) + F.smooth_l1_loss(sp, st)
        if sym_mask_batch[b]:
            # 4-fold symmetry: theta and theta + 90 deg correspond to +(cos, sin) and -(cos, sin)
            loss_minus = F.smooth_l1_loss(cp, -ct) + F.smooth_l1_loss(sp, -st)
            ang_losses.append(torch.minimum(loss_plus, loss_minus))
        else:
            ang_losses.append(loss_plus)

        wid_losses.append(F.smooth_l1_loss(wp, wt))
        vec_norm_sq = cp * cp + sp * sp
        norm_losses.append(((vec_norm_sq - 1.0) ** 2).mean())

    ang_loss = torch.stack(ang_losses).mean() if ang_losses else cos_pred.sum() * 0.0
    wid_loss = torch.stack(wid_losses).mean() if wid_losses else width_pred.sum() * 0.0
    norm_loss = torch.stack(norm_losses).mean() if norm_losses else cos_pred.sum() * 0.0

    total = p_loss + ang_loss + wid_loss + 0.10 * norm_loss

    if anchor_params is not None and anchor_weight > 0.0:
        anchor_reg = 0.0
        for name, param in net.named_parameters():
            if param.requires_grad and name in anchor_params:
                anchor_reg = anchor_reg + ((param - anchor_params[name]) ** 2).mean()
        total = total + anchor_weight * anchor_reg

    return {
        "loss": total,
        "p_loss": float(p_loss.detach().item()),
        "ang_loss": float(ang_loss.detach().item()),
        "wid_loss": float(wid_loss.detach().item()),
        "pred": {"pos": pos_pred, "cos": cos_pred, "sin": sin_pred, "width": width_pred},
    }


def eval_single_sample(net, device, val_dataset, didx, rot_rad, is_sym, iou_threshold):
    """Evaluate one validation sample at a deterministic rotation angle."""
    depth_img = val_dataset.get_depth(didx, rot=rot_rad, zoom=1.0)
    rgb_img = val_dataset.get_rgb(didx, rot=rot_rad, zoom=1.0)
    x_np = np.concatenate((np.expand_dims(depth_img, 0), rgb_img), axis=0).astype(np.float32)
    xc = torch.from_numpy(x_np).unsqueeze(0).to(device)

    gtbbs = val_dataset.get_gtbb(didx, rot=rot_rad, zoom=1.0)
    if is_sym:
        gtbbs = augment_symmetric_gtbbs(gtbbs)

    with torch.no_grad():
        pred = net.predict(xc)
    q_out, ang_out, w_out = post_process_output(
        pred["pos"], pred["cos"], pred["sin"], pred["width"])

    ok = evaluation.calculate_iou_match(
        q_out, ang_out, gtbbs, no_grasps=1, grasp_width=w_out, threshold=iou_threshold)

    gs = detect_grasps(q_out, ang_out, width_img=w_out, no_grasps=1)
    if not gs:
        ang_err = 90.0
    else:
        pa = math.degrees(gs[0].angle)
        ang_err = min(abs((pa - math.degrees(g.angle) + 90.0) % 180.0 - 90.0) for g in gtbbs.grs)
    return ok, ang_err


def validate(net, device, val_dataset, val_indices, sym_flags, iou_threshold):
    """Deterministic multi-angle validation across [0, 15, 30, 45, 60, 75] deg."""
    net.eval()
    if not val_indices:
        return None
    correct, failed = 0, 0
    ang_errs = []
    for didx in val_indices:
        is_sym = bool(sym_flags[didx])
        for deg in VAL_ROTATIONS_DEG:
            ok, err = eval_single_sample(
                net, device, val_dataset, didx, math.radians(deg), is_sym, iou_threshold)
            if ok:
                correct += 1
            else:
                failed += 1
            ang_errs.append(err)
    return {
        "correct": correct,
        "failed": failed,
        "iou": correct / float(max(1, correct + failed)),
        "mean_ang_err": float(np.mean(ang_errs)),
        "med_ang_err": float(np.median(ang_errs)),
    }


def train_epoch(epoch, net, device, train_data, sym_flags, optimizer, batches_per_epoch,
                anchor_params, anchor_weight):
    net.train()
    total_loss, batch_idx = 0.0, 0
    while batch_idx < batches_per_epoch:
        for x, y, didx, _, _ in train_data:
            batch_idx += 1
            if batch_idx > batches_per_epoch:
                break
            xc = x.to(device)
            yc = [yy.to(device) for yy in y]
            sym_batch = [bool(sym_flags[int(i)]) for i in didx]
            lossd = compute_finetune_loss(
                net, xc, yc, sym_batch, anchor_params=anchor_params, anchor_weight=anchor_weight)
            loss = lossd["loss"]
            if batch_idx % 20 == 0:
                logging.info(
                    "Epoch %02d | Batch %02d | loss=%.4f (pos=%.4f ang=%.4f wid=%.4f)",
                    epoch, batch_idx, loss.item(),
                    lossd["p_loss"], lossd["ang_loss"], lossd["wid_loss"])
            total_loss += loss.item()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    return total_loss / max(1, batch_idx)


def build_optimizer(net, args):
    encoder_prefixes = ("conv1", "bn1", "conv2", "bn2", "conv3", "bn3", "res1", "res2", "res3")
    enc_params, dec_params = [], []
    for name, p in net.named_parameters():
        if not p.requires_grad:
            continue
        if name.startswith(encoder_prefixes):
            enc_params.append(p)
        else:
            dec_params.append(p)
    groups = [
        {"params": enc_params, "lr": args.lr * args.encoder_lr_scale},
        {"params": dec_params, "lr": args.lr},
    ]
    if args.optim.lower() == "adam":
        return optim.Adam(groups, lr=args.lr)
    return optim.SGD(groups, lr=args.lr, momentum=0.9)


def run():
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    dt = datetime.datetime.now().strftime("%y%m%d_%H%M")
    save_folder = os.path.join(args.logdir, "%s_%s" % (dt, "_".join(args.description.split())))
    os.makedirs(save_folder, exist_ok=True)
    with open(os.path.join(save_folder, "commandline_args.json"), "w") as f:
        json.dump(vars(args), f, indent=2)

    logging.root.handlers = []
    logging.basicConfig(
        level=logging.INFO,
        filename=os.path.join(save_folder, "log"),
        format="[%(asctime)s] %(levelname)s - %(message)s",
        datefmt="%H:%M:%S")
    console = logging.StreamHandler()
    console.setLevel(logging.INFO)
    console.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%H:%M:%S"))
    logging.getLogger("").addHandler(console)

    device = torch.device("cuda" if (torch.cuda.is_available() and not args.cpu) else "cpu")
    logging.info("Device: %s", device)

    Dataset = get_dataset(args.dataset)
    train_dataset = Dataset(
        args.dataset_path,
        output_size=args.input_size,
        random_rotate=True,
        random_zoom=True,
        include_depth=True,
        include_rgb=True,
        continuous_rotate=not args.no_continuous_rotate,
    )
    val_dataset = Dataset(
        args.dataset_path,
        output_size=args.input_size,
        random_rotate=False,
        random_zoom=False,
        include_depth=True,
        include_rgb=True,
    )
    logging.info("Dataset size: %d | continuous_rotate=%s",
                 train_dataset.length, not args.no_continuous_rotate)

    sym_sessions = set(s.strip().lower() for s in args.symmetric_sessions.split(",") if s.strip())
    sym_flags = build_sym_flags(train_dataset, sym_sessions)
    logging.info("4-fold symmetric sessions=%s (%d single-label samples marked symmetric)",
                 sorted(sym_sessions), int(sym_flags.sum()))

    indices = [i for i in range(train_dataset.length)
               if len(GraspRectangles.load_from_cornell_file(train_dataset.grasp_files[i]).grs) > 0]
    skipped = train_dataset.length - len(indices)
    if skipped:
        logging.warning("Skipped %d sample(s) with no grasp labels", skipped)
    if len(indices) < 2:
        raise RuntimeError("Need at least 2 labeled samples for train/val split")

    if args.ds_shuffle:
        np.random.shuffle(indices)
    split = int(np.floor(args.split * len(indices)))
    split = max(1, min(split, len(indices) - 1))
    train_indices, val_indices = indices[:split], indices[split:]
    logging.info("Train: %d | Val: %d (x%d rotations = %d evals/epoch)",
                 len(train_indices), len(val_indices), len(VAL_ROTATIONS_DEG),
                 len(val_indices) * len(VAL_ROTATIONS_DEG))

    train_data = torch.utils.data.DataLoader(
        train_dataset, batch_size=args.batch_size, num_workers=args.num_workers,
        sampler=torch.utils.data.sampler.SubsetRandomSampler(train_indices))

    if not os.path.isfile(args.pretrained):
        raise FileNotFoundError("Pretrained model not found: " + args.pretrained)
    logging.info("Loading pretrained model: %s", args.pretrained)
    net = torch.load(args.pretrained, map_location=device, weights_only=False)
    net = net.to(device)
    anchor_params = {
        name: p.detach().clone() for name, p in net.named_parameters() if p.requires_grad
    } if args.anchor_weight > 0 else None

    optimizer = build_optimizer(net, args)
    logging.info("Optimizer: %s, lr=%g (encoder_scale=%g, anchor=%g)",
                 args.optim, args.lr, args.encoder_lr_scale, args.anchor_weight)

    init_res = validate(net, device, val_dataset, val_indices, sym_flags, args.iou_threshold)
    if init_res is not None:
        logging.info("Pre-finetune multi-angle Val: %d/%d = %.4f | med_ang_err=%.1f deg | mean_ang_err=%.1f deg",
                     init_res["correct"], init_res["correct"] + init_res["failed"],
                     init_res["iou"], init_res["med_ang_err"], init_res["mean_ang_err"])

    best_score = (-1.0, -999.0)  # (iou, -med_ang_err)
    best_iou = 0.0
    for epoch in range(args.epochs):
        logging.info("=== Epoch %02d/%02d ===", epoch + 1, args.epochs)
        tloss = train_epoch(
            epoch, net, device, train_data, sym_flags, optimizer, args.batches_per_epoch,
            anchor_params, args.anchor_weight)
        logging.info("Train loss: %.4f", tloss)
        res = validate(net, device, val_dataset, val_indices, sym_flags, args.iou_threshold)
        if res is None:
            continue
        iou = res["iou"]
        med_err = res["med_ang_err"]
        logging.info("Multi-angle Val: %d/%d = %.4f | med_ang_err=%.1f deg | mean_ang_err=%.1f deg",
                     res["correct"], res["correct"] + res["failed"],
                     iou, med_err, res["mean_ang_err"])
        score = (round(iou, 4), -med_err)
        if score > best_score or epoch == 0 or (epoch + 1) == args.epochs:
            ckpt = os.path.join(save_folder, "epoch_%02d_iou_%0.2f" % (epoch, iou))
            # Save a clean deep-copied eval model on CPU/device compatible format
            torch.save(copy.deepcopy(net), ckpt)
            logging.info("Saved %s", ckpt)
        if score > best_score:
            best_score = score
        if iou > best_iou:
            best_iou = iou
    logging.info("Done. Best multi-angle val IoU: %.4f (best med_ang_err=%.1f deg). Checkpoints in %s",
                 best_iou, -best_score[1], save_folder)


if __name__ == "__main__":
    run()
