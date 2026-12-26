#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
finetune_network.py
-------------------
Fine-tune GR-ConvNet from the Cornell pretrained weights on your own
Cornell-format RGB-D grasp dataset (collected by collect_grasp_data.py and
labeled by label_grasps.py).

Unlike train_network.py, this script:
  * needs NO tensorboardX / torchsummary (not installed in yolov8-gpu)
  * loads the full pretrained GenerativeResnet module directly with --pretrained
  * uses a small fine-tuning learning rate (--lr, default 1e-4)
  * saves checkpoints via torch.save(net, path), so they can be passed straight
    to grconvnet_grasp_node.py --model <checkpoint>

Run (yolov8-gpu env):
    /home/zf/anaconda3/envs/yolov8-gpu/bin/python finetune_network.py \
        --dataset-path /home/zf/grasp_dataset \
        --pretrained trained-models/cornell-randsplit-rgbd-grconvnet3-drop1-ch32/epoch_19_iou_0.98 \
        --epochs 30 --batches-per-epoch 100 --lr 1e-4 \
        --description cube_finetune
"""

import argparse
import datetime
import json
import logging
import os
import random
import sys

import numpy as np
import torch
import torch.optim as optim
import torch.utils.data

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

# NumPy 2.x removed these aliases; original repo code still uses them.
if not hasattr(np, "int"):
    np.int = int
if not hasattr(np, "float"):
    np.float = float
if not hasattr(np, "bool"):
    np.bool = bool

from inference.post_process import post_process_output  # noqa: E402
from utils.data import get_dataset  # noqa: E402
from utils.dataset_processing import evaluation  # noqa: E402

DEFAULT_PRETRAINED = os.path.join(
    ROOT, "trained-models",
    "cornell-randsplit-rgbd-grconvnet3-drop1-ch32", "epoch_19_iou_0.98")


def parse_args():
    p = argparse.ArgumentParser(description="Fine-tune GR-ConvNet on a Cornell-format dataset")
    p.add_argument("--dataset", type=str, default="cornell", help='Dataset name ("cornell" or "jaquard")')
    p.add_argument("--dataset-path", type=str, required=True, help="Dataset root (contains session sub-dirs)")
    p.add_argument("--pretrained", type=str, default=DEFAULT_PRETRAINED, help="Pretrained GR-ConvNet model file")
    p.add_argument("--input-size", type=int, default=224)
    p.add_argument("--split", type=float, default=0.9, help="Fraction of data for training")
    p.add_argument("--ds-shuffle", action="store_true", default=True, help="Shuffle before split")
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batches-per-epoch", type=int, default=100)
    p.add_argument("--lr", type=float, default=1e-4, help="Adam learning rate (lower than scratch training)")
    p.add_argument("--optim", type=str, default="adam", choices=("adam", "sgd"))
    p.add_argument("--iou-threshold", type=float, default=0.25)
    p.add_argument("--description", type=str, default="finetune")
    p.add_argument("--logdir", type=str, default=os.path.join(ROOT, "logs"))
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--cpu", action="store_true", help="Force CPU")
    return p.parse_args()


def validate(net, device, val_data, iou_threshold):
    net.eval()
    correct, failed, loss_sum = 0, 0, 0.0
    nd = len(val_data)
    if nd == 0:
        return None
    with torch.no_grad():
        for x, y, didx, rot, zoom_factor in val_data:
            xc = x.to(device)
            yc = [yy.to(device) for yy in y]
            lossd = net.compute_loss(xc, yc)
            loss_sum += lossd["loss"].item() / nd
            q_out, ang_out, w_out = post_process_output(
                lossd["pred"]["pos"], lossd["pred"]["cos"],
                lossd["pred"]["sin"], lossd["pred"]["width"])
            # DataLoader collates didx/rot/zoom_factor into 1-element tensors;
            # get_gtbb / GraspRectangle.rotate expect plain Python scalars.
            didx_i = int(didx)
            rot_f = float(rot)
            zoom_f = float(zoom_factor)
            s = evaluation.calculate_iou_match(
                q_out, ang_out,
                val_data.dataset.get_gtbb(didx_i, rot_f, zoom_f),
                no_grasps=1, grasp_width=w_out, threshold=iou_threshold)
            if s:
                correct += 1
            else:
                failed += 1
    return {"correct": correct, "failed": failed, "loss": loss_sum}


def train_epoch(epoch, net, device, train_data, optimizer, batches_per_epoch):
    net.train()
    total_loss, batch_idx = 0.0, 0
    while batch_idx < batches_per_epoch:
        for x, y, _, _, _ in train_data:
            batch_idx += 1
            if batch_idx > batches_per_epoch:
                break
            xc = x.to(device)
            yc = [yy.to(device) for yy in y]
            lossd = net.compute_loss(xc, yc)
            loss = lossd["loss"]
            if batch_idx % 20 == 0:
                logging.info("Epoch %02d | Batch %d | Loss %.4f", epoch, batch_idx, loss.item())
            total_loss += loss.item()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    return total_loss / max(1, batch_idx)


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
    dataset = Dataset(args.dataset_path,
                      output_size=args.input_size,
                      random_rotate=True,
                      random_zoom=True,
                      include_depth=True,
                      include_rgb=True)
    logging.info("Dataset size: %d", dataset.length)

    # Skip samples with empty cpos.txt (no grasp labeled) so DataLoader won't crash
    # in GraspRectangles.center / np.vstack.
    from utils.dataset_processing.grasp import GraspRectangles
    indices = [i for i in range(dataset.length)
               if len(GraspRectangles.load_from_cornell_file(dataset.grasp_files[i]).grs) > 0]
    skipped = dataset.length - len(indices)
    if skipped:
        logging.warning("Skipped %d sample(s) with no grasp labels:", skipped)
        for i in range(dataset.length):
            if i not in indices:
                logging.warning("   %s", os.path.basename(dataset.grasp_files[i]))
    if len(indices) < 2:
        raise RuntimeError("Need at least 2 labeled samples for train/val split")

    if args.ds_shuffle:
        np.random.shuffle(indices)
    split = int(np.floor(args.split * len(indices)))
    split = max(1, min(split, len(indices) - 1))
    train_indices, val_indices = indices[:split], indices[split:]
    logging.info("Train: %d | Val: %d", len(train_indices), len(val_indices))

    train_data = torch.utils.data.DataLoader(
        dataset, batch_size=args.batch_size, num_workers=args.num_workers,
        sampler=torch.utils.data.sampler.SubsetRandomSampler(train_indices))
    val_data = torch.utils.data.DataLoader(
        dataset, batch_size=1, num_workers=args.num_workers,
        sampler=torch.utils.data.sampler.SubsetRandomSampler(val_indices))

    if not os.path.isfile(args.pretrained):
        raise FileNotFoundError("Pretrained model not found: " + args.pretrained)
    logging.info("Loading pretrained model: %s", args.pretrained)
    net = torch.load(args.pretrained, map_location=device, weights_only=False)
    net = net.to(device)

    if args.optim.lower() == "adam":
        optimizer = optim.Adam(net.parameters(), lr=args.lr)
    else:
        optimizer = optim.SGD(net.parameters(), lr=args.lr, momentum=0.9)
    logging.info("Optimizer: %s, lr=%g", args.optim, args.lr)

    best_iou = 0.0
    for epoch in range(args.epochs):
        logging.info("=== Epoch %02d/%02d ===", epoch + 1, args.epochs)
        tloss = train_epoch(epoch, net, device, train_data, optimizer, args.batches_per_epoch)
        logging.info("Train loss: %.4f", tloss)
        res = validate(net, device, val_data, args.iou_threshold)
        if res is None:
            continue
        iou = res["correct"] / float(res["correct"] + res["failed"])
        logging.info("Val: %d/%d = %.4f  (val loss %.4f)",
                     res["correct"], res["correct"] + res["failed"], iou, res["loss"])
        if iou > best_iou or epoch == 0 or (epoch + 1) % 10 == 0:
            ckpt = os.path.join(save_folder, "epoch_%02d_iou_%0.2f" % (epoch, iou))
            torch.save(net, ckpt)
            logging.info("Saved %s", ckpt)
        if iou > best_iou:
            best_iou = iou
    logging.info("Done. Best val IoU accuracy: %.4f. Checkpoints in %s", best_iou, save_folder)


if __name__ == "__main__":
    run()
