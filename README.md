# `auv-tank-pose` — 水下对角双相机 6D 位姿估计工具包（v0.2.0）

[![CI](https://github.com/6615/auv-tank-pose/actions/workflows/ci.yml/badge.svg)](https://github.com/6615/auv-tank-pose/actions/workflows/ci.yml)

面向 **“玻璃拖曳水池（5.280 × 3.520 × 1.280 m）+ 水下内侧高低错位对角双相机（`FOUNDER FD-UAC-01`）+ 鱼雷构型 AUV（`REMUS`）”** 的水下跨介质折射双目 6D 位姿估计、标定与真机验证代码库。

> **重要边界声明**：下文全部仿真评测指标均产自 **Isaac Sim 6.0.1 RTX 原生 `1920 × 1080` 合成渲染**，**不可直接外推为真机精度**。真机部署前须完成空气平板视窗内参标定、水下双目折射联合标定、双机闪光同步测偏及龙门架/固定拖杆独立真值验证（详见 [标定规程](docs/CALIBRATION.md)）。

---

## 一、 安装方式（按 Extras 分组）

自 `v0.2.0` 起，核心包采用 **PEP 562 延迟导入**：`pip install -e .` 仅安装轻量级核心依赖（`numpy`、`scipy`、`pyyaml`、`opencv-python`），`import auv_tank_pose` 不加载 `torch`、`torchvision`、`trimesh` 或 `ultralytics`。

| 安装命令 | 包含依赖 | 适用场景 |
| :--- | :--- | :--- |
| `pip install -e .` | `numpy`, `scipy`, `pyyaml`, `opencv-python` | 折射几何、标定平差、匀速/水动力 EKF、融合与采集工具 |
| `pip install -e '.[viz]'` | + `matplotlib` | 覆盖率分析绘图、敏感性龙卷风图、AprilTag A4 矢量 PDF |
| `pip install -e '.[mesh]'` | + `trimesh` | CAD 网格验证（`verify_metric_mesh.py`）与轮廓精修 |
| `pip install -e '.[apriltag]'` | + `pupil-apriltags` | AprilTag 图像检测与合作标记 6D 位姿解算 |
| `pip install -e '.[vision]'` | + `torch>=2.3`, `torchvision`, `ultralytics`, `trimesh` | 无标记三阶段推理（YOLO + ROI-DSNT + CAD）与评测 |
| `pip install -e '.[train]'` | + `vision`, `pandas` | 训练 YOLO11n-Pose 与 ROI-Zoom DSNT 网络 |
| `pip install -e '.[dev]'` | + `pytest`, `ruff`, `viz`, `mesh`, `apriltag` | 本地开发、静态检查与单元/回归测试 |
| `pip install -e '.[all]'` | 全部可选依赖 | 完整功能（另可按需安装 `open3d` 启用二次误差网格抽稀） |

> **默认联网行为说明**：运行 `scripts/train_tro_roi_net.py` 时，默认 `pretrained=True` 会联网下载 `torchvision` 的 ResNet34 ImageNet 权重（离线环境可传 `--no_pretrained`）；运行 `scripts/train_yolo_pose.py` 时，若本地缺少 `weights/yolo11n-pose.pt`，Ultralytics 会自动从 GitHub 联网下载（AGPL-3.0）。其余脚本与测试均完全离线运行。

---

## 二、 干净 Clone 上可直接运行什么（无需下载数据集或权重）

| 功能 / 脚本 | 所需环境 | 命令示例 | 说明 |
| :--- | :---: | :--- | :--- |
| 核心单元与物理测试 | `.[dev]` | `pytest -m "not assets and not vision and not slow"` | 折射往返、去畸变单调性、AprilTag 翻转、EKF 金标准、融合、标定、同步、龙门架配准 |
| 回归测试（无资产降级模式） | 核心 | `python scripts/run_regression_tests.py` | 自动输出 `SUMMARY: 5 PASS, 4 SKIP, 0 FAIL`（有资产时 `--require-all` 需 `9/9 PASS`） |
| 折射 vs 针孔合成演示 | 核心 | `python scripts/demo_dual_cam_pose_synthetic.py` | `0.5 px` 噪声下双目 Snell 折射 6D 位姿对比 |
| 空气平板视窗内参标定自检 | 核心 | `python scripts/calibrate_intrinsics_air.py --self_test` | 25 视角 0.45–1.48 m 平板折射两阶段自检（输出至 `/tmp`） |
| 双机水下 ChArUco 标定自检 | 核心 | `python scripts/calibrate_dual_charuco.py --self_test` | 12 对双面水下自检 + 20% 留出 RMS + 相邻角点尺度检验 |
| 21 轨迹标定敏感性分析 | 核心 (+`viz`) | `python scripts/sensitivity_study.py` | 输出 127 组扰动容差表与龙卷风图至 `outputs/sensitivity/` |
| 多轨迹位姿级 EKF 评估 | 核心 | `python scripts/eval_ekf_pose_level.py` | 留出种子 `30..49` 三轨迹族 Bootstrap 95% CI 对比 |
| 生成可打印 A4 AprilTag PDF | `.[viz]` | `python scripts/make_apriltag_sheet.py` | 76.0 mm 黑框 + 9.5 mm 白边矢量 PDF 与 50 mm 钢尺校验线 |
| RTSP 冻帧去重自检 | 核心 | `python scripts/capture_rtsp_dual_fduac01.py --self_test_freeze` | 故障注入验证冻帧 0 重复写盘 |
| 五轴龙门手眼标定与测偏自检 | 核心 | `python scripts/register_gantry.py --self_test_5axis` | 18 站 XYZ+Yaw/Pitch 手腕杆臂标定 + 95 ms RTSP 延迟对齐 |
| 真机零人工自动标注与抹夹具自检 | 核心 | `python scripts/export_real_gantry_dataset.py --self_test` | 五轴真值 Snell 折射投影 7 关键点 + 26.5 cm 抱箍/立柱水色擦除 |
| 视场覆盖率分析 | `.[viz]` | `python scripts/analyze_fduac01_coverage.py` | 输出覆盖率 JSON 与图表至 `outputs/analyze_fduac01_coverage/` |

> **外部资产与环境复现**：仿真数据集（`datasets/`）、训练权重（`weights/`）与度量网格的校验清单与拉取命令见 **[`docs/ASSETS.md`](docs/ASSETS.md)**（支持 `python scripts/fetch_assets.py` 一键 SHA-256 校验拉取）；精确软硬件依赖版本（含 `open3d 0.18.0` 与公开 `IsaacSwim` 提交号）见 **[`docs/ENVIRONMENT.md`](docs/ENVIRONMENT.md)**。

---

## 三、 核心文档与工具链导航

- **资产清单与拉取校验**：[`docs/ASSETS.md`](docs/ASSETS.md)、[`assets/manifest.json`](assets/manifest.json)、[`scripts/fetch_assets.py`](scripts/fetch_assets.py)、[`scripts/verify_metric_mesh.py`](scripts/verify_metric_mesh.py)
- **环境与依赖记录**：[`docs/ENVIRONMENT.md`](docs/ENVIRONMENT.md)
- **镜头与水下折射标定规程 + WP6.1 敏感性容差表**：[`docs/CALIBRATION.md`](docs/CALIBRATION.md)
- **AprilTag 打印规范与角点来源约定**：[`docs/APRILTAG_PRINTING.md`](docs/APRILTAG_PRINTING.md)、[`scripts/make_apriltag_sheet.py`](scripts/make_apriltag_sheet.py)
- **EKF 根因诊断、多轨迹调参与阶段 B 复核**：[`docs/EKF_TUNING.md`](docs/EKF_TUNING.md)、[`configs/ekf_tuned.yaml`](configs/ekf_tuned.yaml)
- **真机同步、五轴龙门手眼标定与全自动真机训练集导出**：[`scripts/capture_rtsp_dual_fduac01.py`](scripts/capture_rtsp_dual_fduac01.py)（JSONL 防掉电 + `--no_preview`）、[`scripts/estimate_flash_offset.py`](scripts/estimate_flash_offset.py)、[`scripts/run_pose_on_recording.py`](scripts/run_pose_on_recording.py)、[`scripts/register_gantry.py`](scripts/register_gantry.py)（支持三轴 Kabsch 与五轴 `XYZ + Yaw/Pitch` 伺服手腕手眼标定 + RTSP 延迟对齐）、[`scripts/export_real_gantry_dataset.py`](scripts/export_real_gantry_dataset.py)（零人工 Snell 折射标注 + 26.5 cm 抱箍/立柱水色擦除 + `70% Sim + 30% Real` 混训列表生成）、[`scripts/eval_vs_gantry.py`](scripts/eval_vs_gantry.py)
- **变更记录**：[`CHANGELOG.md`](CHANGELOG.md)

---

## 四、 核心创新点与系统参数概要

1. **高低错位水下内侧对角双相机布局**：`Cam1 (0.22, 0.22, 0.42) m` 与 `Cam2 (5.06, 3.30, 0.68) m`（垂向错层 `26 cm`，基线 `5.743 m`），在 `5.280 × 3.520 × 1.050 m` 水池核心工作区实现 **`85.5%`** 良态（`≥ 2°` 视差）双目覆盖与 **`100.0%`** 单/双目可见覆盖。
2. **精确双层 Flat-Port Snell 折射与收敛去畸变**：`SubmergedCamera` 实现 `Air → Glass → Water` 精确正反投影（无畸变往返 `4.69 × 10⁻¹³ px`；WP5.1 修复 OpenCV 4/5 迭代去畸变后，带径向畸变 `(-0.20, 0.03)` 全图四角往返误差从 `3.07 px` 降至 `< 10⁻¹² px`）及径向+切向单调性校验。
3. **三阶段无标记 6D 位姿估计**：手性保持 `YOLO11n-Pose`（`fliplr=0, flipud=0`）→ 高分辨 `2:1` `ROI-Zoom DSNT`（自遮挡展宽正则 + 三层证据门控，`0` 空图/噪声误报）→ 向量化 Möller-Trumbore 自遮挡剔除（透明亚克力中段 `|x| ≤ 0.235 m`）+ Z-Buffer 前表面 CAD 轮廓精修（`0` 背面穿透，支持 `--ignore_dorsal_sting_mount`）。
4. **IPPE 多候选 AprilTag 抗翻转参考**：WP4.2 在每台相机可见标签上引入 `SOLVEPNP_IPPE` 双解候选与 `init_strategy="refine_all"` 多候选精修及亚像素歧义判别，彻底消除单标签远距斜视平面翻转。
5. **模块化 EKF 与视觉优先融合（`PoseFusion`）**：保留 6-DoF Fossen 水动力后端（供未来实测辨识参数后启用）的同时，新增 `constant_velocity` 运动模型、`max_coast_s` 滑行超时门控与 `vision_first` 策略，在 60 条留出多轨迹上将离群接受率从 `30.3%` 降至 **`0.57%`**、p95 位置误差从 `112 mm` 降至 **`16.3 mm`**。

完整水池/相机/REMUS 7 关键点配置见 [`configs/tank_and_cameras.yaml`](configs/tank_and_cameras.yaml)。

---

## 五、 仿真定量结果对比（v1 基线 vs v2 改进复核）

> 默认脚本参数仍保持与 v1 严格一致（经 `scripts/compare_results.py` 逐项复核零偏差）；新结果全部独立输出至 `*_v2.json` / `*_v2.png`，不覆盖历史基线。

### 5.1 无标记三阶段与 AprilTag 参考（48 帧未见 3D 轨迹，清水 A / 同族降质 B / 未见 OOD C）

- v1 完整 JSON：[`docs/results/tro_markerless_upgrade_results.json`](docs/results/tro_markerless_upgrade_results.json)
- v2 完整 JSON（`--apriltag_init_strategy refine_all --fusion_policy vision_first --ekf_motion_model constant_velocity --ekf_config configs/ekf_tuned.yaml --tau_cruise 0 --ekf_init_speed 0`）：[`docs/results/tro_markerless_upgrade_results_v2.json`](docs/results/tro_markerless_upgrade_results_v2.json)

| 评测管线 | 2Cam/1Cam/未解 | Mean Pos (已解) | Med Pos | Pitch/Yaw | Mean Roll | Med Roll | Med SO(3) | 关键备注 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **A1 (v1 legacy). AprilTag + Snell** | 48 / 0 / 0 | 77.21 mm | 7.99 mm | 12.67° | 10.15° | 0.22° | 0.33° | **已知问题（F1）**：前 15 帧远距单标平面翻转导致均值畸高（Mean SO(3) `25.94°`） |
| **A1 (v2 `refine_all`). AprilTag + Snell** | 48 / 0 / 0 | **5.08 mm** | **4.22 mm** | **0.09°** | **0.18°** | **0.19°** | **0.24°** | **WP4.2 修复**：0 帧无歧义翻转，Mean SO(3) `0.25°`（降幅 >100×） |
| **A2. Full-Image YOLO + Naive Pinhole** | 32 / 0 / 16 | 290.55 mm | 306.82 mm | 12.18° | 15.60° | 17.14° | 26.17° | 无折射对照 |
| **A3. V1 Full-Image YOLO + Snell** | 43 / 0 / 5 | 30.93 mm | 20.03 mm | 2.88° | 14.32° | 16.65° | 17.84° | V1 基线 |
| **A4. V2 ROI-DSNT + Snell（冷启动无 CAD）** | 43 / 0 / 5 | 20.68 mm | **6.52 mm** | 0.79° | 2.96° | **1.64°** | **2.11°** | 无先验冷启动 |
| **A5a. V2+ ROI-DSNT + ZBuf-CAD（冷启动）** | 43 / 0 / 5 | **17.94 mm** | **6.52 mm** | **0.70°** | **2.95°** | **1.64°** | **2.11°** | 当前纯视觉冷启动最优 |
| **A5b. V2+ ROI-DSNT + ZBuf-CAD（自历史）** | 43 / 5 / 0 | 47.29 mm | 6.85 mm | 0.89° | 3.23° | 1.80° | 2.27° | 含 5 帧单目 |
| **A6 (v1 `legacy` + `hydro`). V2+ EKF** | 43 / 4 / 1 | 18.17 mm | 6.41 mm | 0.81° | 5.97° | 4.62° | 4.85° | **已知问题（F7）**：未辨识 `bg_z=0.012` 静回复力矩与 24° 强迫横滚错配 |
| **A6 (v2 `vision_first` + `CV`). V2+ EKF** | 43 / 4 / 1 | 30.38 mm | 7.08 mm | 1.01° | 5.25° | **2.12°** | **2.31°** | Med SO(3) 降 52%、Med Roll 降 54%（对称偏航角加速度 `alpha_psd` 修复快弯拒收，详见 `EKF_TUNING.md`） |
| **B2a / B2b. 同族降质纯视觉（冷启动 / 自历史）** | 33/0/15 · 41/7/0 | 24.37 / 42.56 mm | 8.97 / 11.74 mm | 0.87° / 1.05° | 4.61° / 4.85° | 2.03° / 2.69° | 2.83° / 3.51° | |
| **B3 (v1 → v2). 同族降质 + EKF** | 40/3/5 → 41/2/5 | 28.75 → 40.44 mm | 9.34 → 11.89 mm | 1.05° → 1.34° | 7.00° → 8.06° | 5.07° → **2.48°** | 5.21° → **3.08°** | v2 横滚中位数与 SO(3) 均优于纯视觉自历史 `B2b` |
| **C2 (v1 → v2). 未见 OOD + EKF** | 35 / 6 / 7 | 17.12 → 22.39 mm | 9.69 → 13.03 mm | 0.86° → 0.97° | 8.49° → 7.60° | 6.60° → **3.98°** | 6.62° → **4.15°** | 未见泥沙+暗角+运动模糊+JPEG Q28 流 |

### 5.2 多轨迹 10 序列泛化评测（480 帧未见轨迹，三类工况 + 95% Trajectory Bootstrap CI）

在完全留出的 10 条 Isaac Sim 6.0.1 RTX `1920 × 1080` 未见轨迹（`kinematic` ×4、`hydro` ×3、`towed` ×3，共 **480 帧双目图像 × 无标记/AprilTag 两套外观 = 960 对**，种子 `30..33`）上复核双相机 7 条管线的泛化性与统计显著性（完整 JSON：[`docs/results/multi_traj_10seq_results.json`](docs/results/multi_traj_10seq_results.json)，复现脚本：[`scripts/generate_multi_traj_isaac.py`](scripts/generate_multi_traj_isaac.py) + [`scripts/evaluate_multi_traj_benchmark.py`](scripts/evaluate_multi_traj_benchmark.py)）：

| 评测管线 | 已解率 (双/单目) | 中位位置 `[95% CI]` | 均值位置 | 中位横滚 `[95% CI]` | 中位 SO(3) | 无歧义翻转 (>10°) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **A1 (v1 legacy). AprilTag + Snell** | 85.0% (408/0) | 18.25 `[10.17, 180.78]` mm | 81.30 mm | 0.26° `[0.17, 1.44]` | 0.59° | 92 |
| **A1 (v2 `refine_all`). AprilTag + Snell** | 85.0% (408/0) | 15.91 `[10.12, 20.00]` mm | **17.35 mm** | **0.20°** `[0.16, 0.26]` | **0.51°** | **0** |
| **A3 (V1). YOLO + Snell** | 88.1% (423/0) | 30.19 `[21.58, 46.38]` mm | 57.41 mm | 3.96° `[2.56, 9.03]` | 4.52° | 116 |
| **A5a (V2+). 纯视觉冷启动（ROI+CAD）** | 85.2% (409/0) | **10.10** `[7.60, 15.30]` mm | 18.33 mm | **1.46°** `[0.98, 1.96]` | **1.67°** | 3 |
| **A5b (V2+). 纯视觉自历史（ROI+CAD）** | 95.6% (410/49) | 12.26 `[8.70, 19.86]` mm | 31.39 mm | 1.51° `[1.01, 2.04]` | 1.80° | 10 |
| **A6 (v1). 水动力 EKF（legacy）** | 93.1% (410/37) | **9.97** `[7.87, 16.66]` mm | 19.08 mm | 1.65° `[0.89, 3.00]` | 1.89° | 11 |
| **A6 (v2). 视觉优先 + 匀速 EKF** | **96.2%** (410/52) | 11.42 `[8.29, 17.01]` mm | 25.47 mm | 1.58° `[1.02, 2.15]` | 1.83° | 17 |

> **分工况核心发现**：(1) **真实水动力轨迹 (`hydro`, 3 条)** 上，`A6 (v1) Hydro EKF` 表现最优（中位 **`9.85 mm` / `1.37°` 横滚、0 翻转**），验证了动力学模型与真实物理一致时水动力先验的增益；(2) **强迫大横滚机动 (`kinematic`, 4 条)** 上，`A6 (v2) VisFirst+CV` 将 `Hydro EKF` 的横滚中位误差从 `3.79°` 降至 **`2.21°`**、已解率从 `89.1%` 提至 **`95.3%`**；(3) **分段直航拖曳 (`towed`, 3 条)** 上，`A6 (v2)` 达到 **`100.0%`（144/144）求解率**（`15.05 mm / 1.10°`，仅 1 帧单目偏离 `>10°`）；(4) `A1 (v2)` 将 10 条序列的 AprilTag 无歧义翻转从 **`92 帧 → 0 帧`**，而全艇 `0.78 m` 尺度的无标记 `A5a` 在远距半池轨迹上仍能保持双目可见，跨 10 条轨迹的中位位置精度（`10.10 mm`）反超 `76 mm` 侧面 AprilTag（`15.91 mm`）。

### 5.3 核心可视化图集

| 10 条未见轨迹（480 帧）多工况评测汇总（+95% CI） | 标定误差与时间同步龙卷风敏感性图（WP6.1，21 轨迹） |
| :---: | :---: |
| ![10 序列多工况汇总](docs/figures/multi_traj_10seq_summary.png) | ![标定敏感性龙卷风图](docs/figures/sensitivity_tornado.png) |

| T-RO 无标记升级曲线（v2：含 AprilTag 抗翻转与匀速视觉优先融合） | ROI-DSNT + Z-Buffer 前表面 CAD 轮廓展示 |
| :---: | :---: |
| ![T-RO 无标记升级曲线 v2](docs/figures/tro_markerless_upgrade_curves_v2.png) | ![ROI-CAD 展示](docs/figures/tro_roi_cad_showcase.png) |

| FD-UAC-01 错层双机视场与 `≥2°` 视差覆盖图 |
| :---: |
| ![双机覆盖率](docs/figures/fduac01_tank_coverage.png) |

---

## 六、 核心算法包结构

```text
src/auv_tank_pose/
├── __init__.py               # PEP 562 延迟导入入口（完整保留 21 个公开符号，零重依赖加载）
├── _compat.py                # OpenCV 冲突检测与运行时元信息采集
├── config.py                 # 统一配置加载、相对路径解析与内参覆盖构造
├── refractive_stereo.py      # Flat/Dome-Port Snell 折射、收敛去畸变、单调性检查与多候选折射 PnP
├── apriltag_pose.py          # AprilTag 角点来源适配（opencv/official）、IPPE 双解候选与歧义判别
├── trajectories.py           # README 48 帧曲线、三族随机轨迹生成器与时间偏移 SLERP 插值
├── hydro_ekf.py              # 12-DoF SE(3) EKF（支持 hydro / constant_velocity、可配 Q/P0 与滑行超时）
├── fusion.py                 # 统一融合控制器 PoseFusion（legacy / vision_first）
├── calibration_charuco.py    # 双机水下折射平差、20% 留出检验、相邻角点尺度检验、正背面与视窗倾角估计
├── intrinsics_calibration.py # 空气平板视窗两阶段内参/畸变标定与单调性门控
├── synthetic_render.py       # 分片单应平面靶标合成渲染器（(8,6) 兼容与 (32,24) 亚像素精度）
├── capture.py                # StereoPairGate 冻帧去重、JSONL 掉电安全日志、闪光亚帧测偏与 PTS 回归
├── gantry.py                 # 三轴 Kabsch 与五轴手腕手眼标定、RTSP 延迟互相关及 6-DoF 真机评测
├── real_dataset_export.py    # 零人工五轴真值 Snell 折射标注、光线遮挡判别与抱箍/立柱水色擦除
├── regression.py             # 9 项模块化物理/光学/对抗/资产隔离回归检查
├── underwater_degradation.py # 同族水下与未见 OOD 光学退化增强
├── roi.py                    # 保长宽比 2:1 鱼雷 ROI 裁剪与坐标映射
├── cad_refiner.py            # 向量化 Möller-Trumbore 遮挡剔除与 Z-Buffer CAD 轮廓精修
├── roi_dsnt_net.py           # ResNet34-FPN + DSNT 高分辨关键点与各向异性展宽网络
└── tro_markerless_pose.py    # 三阶段无标记推理封装与向后兼容重导出
```
