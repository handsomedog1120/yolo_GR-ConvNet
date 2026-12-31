# YOLO + GR-ConvNet 实时抓取角度（deeyea RGB-D）

本仓库基于 [skumra/robotic-grasping](https://github.com/skumra/robotic-grasping) 的 GR-ConvNet，
扩展了 **YOLO 目标引导 + Orbbec deeyea RGB-D 相机** 的实时抓取角度检测，以及自定义物体数据采集、
标注与微调的完整工具链。所有脚本统一在 `yolov8-gpu` conda 环境运行。

## 功能概览
- `grconvnet_grasp_node.py`：订阅 deeyea 彩色/深度话题与 YOLO 检测 JSON，对每个目标物体裁 ROI 后
  单独跑 GR-ConvNet，输出抓取角度（图像平面内 `[-90°, 90°)`）、3D 抓取中心和夹爪宽度；
  发布 `/yolo_grasp/grconvnet_image`、`/yolo_grasp/grasp_poses`，并提供 `http://127.0.0.1:8901` 实时画面。
- `run_yolo_grconvnet.sh`：一键启动 roscore + deeyea 相机 + YOLO 检测 + GR-ConvNet 节点。
- `collect_grasp_data.py` / `run_collect_data.sh`：按 Cornell 格式采集自定义物体的 RGB-D 样本。
- `label_grasps.py`：PyQt5 交互式抓取矩形标注工具，拖拽长轴即夹爪张开方向，自动写 `cpos.txt`。
- `finetune_network.py`：从 Cornell 预训练权重微调，产出可直接传给节点 `--model` 的 checkpoint。

## 环境与依赖
- conda 环境 `yolov8-gpu`（Python 3.10、torch 2.4.1+cu121、ultralytics、opencv、scikit-image、scipy、imageio、PyQt5）
- ROS Noetic：`export PYTHONPATH=/opt/ros/noetic/lib/python3/dist-packages`
- 需同时 source 相机所在工作空间与 YOLO 检测节点所在工作空间（脚本内已按本机路径配置，按实际修改）

## 预训练权重与微调模型
- **自训微调模型已随仓库提供**，位于 `trained-models/finetuned/`，每一轮包含若干 epoch
  checkpoint、训练参数 `commandline_args.json` 和完整日志 `log`（均基于 Cornell 预训练权重在
  自定义 cube 数据上微调）：
  | 目录 | 数据规模 | 最佳验证 IoU | 说明 |
  |---|---|---|---|
  | `261226_1707_cube_cylinder` | 26 张 | 0.67 | 首轮小规模试训 |
  | `261226_1740_cube_cylinder` | 147 张 | 0.93 | 仅 0°/90° 离散旋转增强 |
  | `261226_1918_cube_cylinder` | 147 张 | 0.67 | 仅 0°/90° 离散旋转增强 |
  | `261231_1541_cube_cylinder_v2` | 147 张 × 连续 360° | **0.79 (任意角中位误差 4.4°)** | **默认加载**：连续任意角度增强 + 正样本掩码角度损失 + 四重对称对齐 |

  可直接用于实时检测，`--model` 传目录会自动选 IoU 最高的 checkpoint：
  ```bash
  ./run_yolo_grconvnet.sh --model trained-models/finetuned/261226_1740_cube_cylinder
  ```
- **72MB 的原版预训练权重不含在仓库中**。若要从头微调，请从原作者仓库下载后放到 `trained-models/` 下：
  ```bash
  mkdir -p trained-models/cornell-randsplit-rgbd-grconvnet3-drop1-ch32
  # 将 epoch_19_iou_0.98 放入该目录
  ```
  完整权重见 https://github.com/skumra/robotic-grasping/tree/master/trained-models 。

## 快速开始
```bash
cd ~/GR-ConvNet/robotic-grasping-master
./run_yolo_grconvnet.sh
# 浏览器打开 http://127.0.0.1:8901
```
指定微调后的模型（`--model` 可直接传日志目录，会自动选 IoU 最高的 checkpoint）：
```bash
./run_yolo_grconvnet.sh --model logs/<训练目录>
```

## 采集 → 标注 → 微调
```bash
# 1. 采集（每物体 100~200 张，多朝向、多摆放；--require-yolo 只存检测到物体的帧）
./run_collect_data.sh --out /home/zf/grasp_dataset --session cube --auto --interval 0.6

# 2. 标注（按住左键沿夹爪张开方向拖线；A/D 翻页，Z 撤销，C 清空，Q 退出）
DISPLAY=:0 ~/anaconda3/envs/yolov8-gpu/bin/python label_grasps.py /home/zf/grasp_dataset/cube

# 3. 微调（会自动跳过无标注样本）
~/anaconda3/envs/yolov8-gpu/bin/python finetune_network.py \
    --dataset-path /home/zf/grasp_dataset \
    --epochs 30 --batches-per-epoch 100 --batch-size 8 --lr 1e-4 --description cube_cylinder

# 4. 用微调权重跑实时检测
./run_yolo_grconvnet.sh --model logs/<新训练目录>
```

## 数据格式（Cornell）
```
<dataset>/<session>/pcd0001r.png     RGB uint8
                    pcd0001d.tiff    深度 float32，单位米
                    pcd0001cpos.txt  每 4 行 "x y" 表示一个抓取矩形四角
```
抓取矩形长轴 = 夹爪张开方向，角度通过官方 `Grasp.as_gr` 与训练/推理保持完全一致。

---

# Antipodal Robotic Grasping (原仓库说明)
We present a novel generative residual convolutional neural network based model architecture which detects objects in the camera’s field of view and predicts a suitable antipodal grasp configuration for the objects in the image.

This repository contains the implementation of the Generative Residual Convolutional Neural Network (GR-ConvNet) from the paper:

#### Antipodal Robotic Grasping using Generative Residual Convolutional Neural Network

Sulabh Kumra, Shirin Joshi, Ferat Sahin

[arxiv](https://arxiv.org/abs/1909.04810) | [video](https://youtu.be/cwlEhdoxY4U)

[![PWC](https://img.shields.io/endpoint.svg?url=https://paperswithcode.com/badge/antipodal-robotic-grasping-using-generative/robotic-grasping-on-cornell-grasp-dataset)](https://paperswithcode.com/sota/robotic-grasping-on-cornell-grasp-dataset?p=antipodal-robotic-grasping-using-generative)

If you use this project in your research or wish to refer to the baseline results published in the paper, please use the following BibTeX entry:

```
@inproceedings{kumra2020antipodal,
  author={Kumra, Sulabh and Joshi, Shirin and Sahin, Ferat},
  booktitle={2020 IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS)}, 
  title={Antipodal Robotic Grasping using Generative Residual Convolutional Neural Network}, 
  year={2020},
  pages={9626-9633},
  doi={10.1109/IROS45743.2020.9340777}}
}
```

## Requirements

- numpy
- opencv-python
- matplotlib
- scikit-image
- imageio
- torch
- torchvision
- torchsummary
- tensorboardX
- pyrealsense2
- Pillow

## Installation
- Checkout the robotic grasping package
```bash
$ git clone https://github.com/skumra/robotic-grasping.git
```

- Create a virtual environment
```bash
$ python3.6 -m venv --system-site-packages venv
```

- Source the virtual environment
```bash
$ source venv/bin/activate
```

- Install the requirements
```bash
$ cd robotic-grasping
$ pip install -r requirements.txt
```

## Datasets

This repository supports both the [Cornell Grasping Dataset](https://www.kaggle.com/oneoneliu/cornell-grasp) and
[Jacquard Dataset](https://jacquard.liris.cnrs.fr/).

#### Cornell Grasping Dataset

1. Download the and extract [Cornell Grasping Dataset](https://www.kaggle.com/oneoneliu/cornell-grasp). 
2. Convert the PCD files to depth images by running `python -m utils.dataset_processing.generate_cornell_depth <Path To Dataset>`

#### Jacquard Dataset

1. Download and extract the [Jacquard Dataset](https://jacquard.liris.cnrs.fr/).


## Model Training

A model can be trained using the `train_network.py` script.  Run `train_network.py --help` to see a full list of options.

Example for Cornell dataset:

```bash
python train_network.py --dataset cornell --dataset-path <Path To Dataset> --description training_cornell
```

Example for Jacquard dataset:

```bash
python train_network.py --dataset jacquard --dataset-path <Path To Dataset> --description training_jacquard --use-dropout 0 --input-size 300
```

## Model Evaluation

The trained network can be evaluated using the `evaluate.py` script.  Run `evaluate.py --help` for a full set of options.

Example for Cornell dataset:

```bash
python evaluate.py --network <Path to Trained Network> --dataset cornell --dataset-path <Path to Dataset> --iou-eval
```

Example for Jacquard dataset:

```bash
python evaluate.py --network <Path to Trained Network> --dataset jacquard --dataset-path <Path to Dataset> --iou-eval --use-dropout 0 --input-size 300
```

## Run Tasks
A task can be executed using the relevant run script. All task scripts are named as `run_<task name>.py`. For example, to run the grasp generator run:
```bash
python run_grasp_generator.py
```

## Run on a Robot
To run the grasp generator with a robot, please use our ROS implementation for Baxter robot. It is available at: https://github.com/skumra/baxter-pnp
