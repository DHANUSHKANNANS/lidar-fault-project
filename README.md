# LiDAR Fault Benchmarking

Benchmarking LiDAR fault detection using LLM-generated fault
scenarios and a MiniPointNet classifier on KITTI data.

## Overview

LiDAR sensors can degrade or fail in ways that affect a robot's
perception. This project simulates such faults on point clouds
and tests how well a lightweight neural network identifies them.

## Project structure

| File | Purpose |
|------|---------|
| `config.py` | Project settings |
| `scene_gen.py` | Scene generation |
| `fault_library.py` | Fault definitions |
| `model.py` | Model architecture |
| `train.py` | Model training |
| `classifier.py` | Fault classification |
| `benchmark.py` | Evaluation and benchmarking |
| `main.py` | Main script |

## Setup

```bash
git clone https://github.com/DHANUSHKANNANS/lidar-fault-project.git
cd lidar-fault-project
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Data

This project uses the [KITTI dataset](https://www.cvlibs.net/datasets/kitti/),
which is not included in this repository.

## Usage

```bash
python main.py
```

## Author

**Dhanush Kannan S** ([GitHub](https://github.com/DHANUSHKANNANS))
