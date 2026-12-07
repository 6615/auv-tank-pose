# 实验环境与复现依赖记录（WP3）

本文档记录生成本仓库已提交仿真数据、训练权重与评测 JSON 的精确软硬件环境。

## 一、 硬件与驱动
- **GPU**：NVIDIA GeForce RTX 4090（24 GB）
- **NVIDIA 驱动**：`595.84`
- **CPU / 操作系统**：32 核 Linux (x86_64)

## 二、 视觉训练与评测环境（`pose` 环境）

生成 `docs/results/tro_markerless_upgrade_results*.json` 与 `docs/results/sim_closed_loop_results*.json` 时的精确包版本：

| 依赖项 | 精确版本 | 备注 |
| :--- | :--- | :--- |
| Python | `3.11.0` | |
| `numpy` | `1.26.4` | |
| `scipy` | `1.17.1` | |
| `opencv-python` | `4.9.0.80` | OpenCV 4.x，WP5.1 使用 `cv2.undistortPointsIter` |
| `pyyaml` | `6.0.3` | |
| `matplotlib` | `3.11.2` | |
| `torch` | `2.5.1+cu121` | CUDA 12.1 |
| `torchvision` | `0.20.1+cu121` | `ROIZoomDSNTNet(pretrained=True)` 会联网下载 ImageNet ResNet34 权重 |
| `ultralytics` | `8.4.228` | AGPL-3.0；`train_yolo_pose.py` 的 `read_results_csv` 补丁已在此版本验证 |
| `trimesh` | `5.2.0` | |
| `open3d` | `0.18.0` | **已安装**：原评测结果在 `CADContourRefiner` 中使用了 `open3d` 二次误差网格抽稀（见 WP1.5 `cad_decimation="auto"`） |
| `pupil-apriltags` | `1.0.4.post11` | |

> 另：CI 核心测试与干净安装验证在独立 Python `3.12` venv（无 `torch/trimesh/open3d/ultralytics`，OpenCV `5.1.0`）以及 GitHub Actions `Python 3.10 / 3.12` 矩阵上完成。

## 三、 仿真数据生成环境（`isaac` 环境）

生成 `datasets/remus_yolo_pose` 与 `datasets/sim_eval_traj` 时的精确版本：

| 组件 | 版本 / 来源 | 备注 |
| :--- | :--- | :--- |
| Python | `3.12.14` | |
| Isaac Sim | `6.0.1.0` | RTX 路径追踪渲染 |
| Isaac Lab | `6.1.14` | |
| `torch` / `warp-lang` | `2.11.0+cu128` / `1.13.0` | |
| **`isaacswim`** | `0.1.2` | **公开仓库**：`https://github.com/danyichen/IsaacSwim.git`<br>提交号：`931141a38a4d1057b12174242ed09e668e0619a1`（2026-11-30） |

> 因为 `IsaacSwim` 为公开仓库，具备 Isaac Sim 6.0.1 RTX 硬件的复现者可完整重跑 `scripts/generate_isaac_dataset.py`；无 RTX/Isaac 环境的复现者可直接通过 `docs/ASSETS.md` 获取渲染好的数据集。
