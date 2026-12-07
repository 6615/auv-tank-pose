# `auv-tank-pose` — 水下对角双相机 6D 位姿估计核心参数、实验结果与算法库

面向 **“玻璃拖曳水池 + 水下内侧高低错位对角双相机（`FOUNDER FD-UAC-01`）+ 鱼雷构型 AUV（`REMUS`）”** 的水下跨介质折射双目 6D 位姿估计核心代码库。

本仓库仅保留**便于同行 review 与提 PR 的核心内容**：
1. **所有参数与具体设定**（水池/相机/视窗折射/`REMUS` 7 关键点/双模型训练超参/水动力 EKF 参数）
2. **核心实验可视化与定量结果**（`docs/figures/` 与 `docs/results/`）
3. **核心算法源码与训练/评测/回归测试脚本**（`src/auv_tank_pose/` 与 `scripts/`，不包含大体积合成数据集、模型权重与第三方子仓库）

---

## 一、 核心参数与具体设定

完整机读配置文件见 [`configs/tank_and_cameras.yaml`](configs/tank_and_cameras.yaml)。

### 1.1 水池、光学介质与双相机布局（`FOUNDER FD-UAC-01`）

| 类别 | 参数项 | 数值 / 设定 | 依据 / 备注 |
| :--- | :--- | :--- | :--- |
| **水池几何** | 玻璃内壁净空间 (`X × Y × Z`) | **`5.280 × 3.520 × 1.280 m`** | 实测 `Towing_Tank_Upgrade.stl`（四壁厚 `16.0 mm`） |
| | 拟定实验/仿真水深 | `1.05 m` | 现场可调，需实测液面高度 |
| | 龙门架标称可用空间 / 初始点 `P0` | `5.60 × 3.68 × 0.92 m` / `(1.47, 2.10, 0.90) m` | `tank_to_gantry_transform_calibrated: false`（现场需配准） |
| | 顶部竖直拖杆支座遮挡豁免区 | `60.15 × 60.0 × 73.77 mm`（算法豁免半宽 `±45 mm`） | 拖曳试验开启 `ignore_dorsal_sting_mount=True` |
| **光学折射率** | `n_air / n_glass / n_water` | `1.0003 / 1.5200 / 1.3330` | 标称先验，现场结合水温与视窗材质复核 |
| **相机型号与壳体** | 型号 / 分辨率 / 镜头 | `FOUNDER FD-UAC-01` / **`1920 × 1080`** / `2.8 mm`（`F1.2`） | 316L 不锈钢平面视窗壳体，`50 m` 防水，RTSP/ONVIF |
| | 壳体实测尺寸 | 筒径 `Ø70 mm`，含接头总长 `109.8 mm`，光轴高 `90 mm`，总高 `125 mm` | 距两内壁均留 `0.22 m`（反光轴侧裕量 `> 264 mm`） |
| | 同步方式 | 主机单调时钟配对 + 严格递增序号门控 | 无硬件同步线，真机需闪光法标定曝光偏移 |
| **双机内参（先验）** | `fx, fy, cx, cy` / `dist_coeffs` | `965.5, 965.5, 960.0, 540.0` / `[0, 0, 0, 0, 0]` | 仿真标称先验，真机下水前须空气畸变+水下折射标定 |
| | 平面视窗参数（`flat_port`） | `port_distance_m = 0.008 m`，`port_glass_thickness_m = 0.005 m` | 空气-玻璃-水双层 Snell 折射 |
| **高低错位机位** | `cam_1` 位置 / 朝向 | `[0.22, 0.22, 0.42] m` → `[2.64, 1.76, 0.54] m` | 高低错位 `26 cm` 将 180° 共线退化线移出水平巡航面 |
| | `cam_2` 位置 / 朝向 | `[5.06, 3.30, 0.68] m` → `[2.64, 1.76, 0.54] m` | 对角基线 **`5.743 m`** |
| | 水下有效视场 / 核心 3D 双目覆盖率 | `63.87° × 42.94°` / **`85.5%`**（满足 `≥ 2°` 视差） | 任意单/双目覆盖率 `100.0%` |

### 1.2 鱼雷型 AUV（`REMUS`）几何与 7 表面关键点

视觉本体坐标系：`+X` 朝机首、`+Y` 朝左舷、`+Z` 朝背部凸台。外壳水密网格总长 `0.778428 m`、主筒径 `0.114570 m`、翼展 `0.157162 m`、排水体积 `6.736042 L`（浮心 `[+0.036840, 0.0, +0.003406] m`）。全部 7 个关键点严格吸附于外表面网格（最大残差 `0.000638 mm`）：

| # | 关键点名称 | `X (m)` | `Y (m)` | `Z (m)` | 几何位置 |
| :-: | :--- | ---: | ---: | ---: | :--- |
| 0 | `nose_tip` | `+0.389214` | `0.000000` | `+0.019414` | 艇首尖端 |
| 1 | `tail_tip` | `-0.389205` | `-0.000001` | `+0.000621` | 尾部尖端 |
| 2 | `dorsal_tower_top` | `+0.314791` | `0.000000` | `+0.082691` | 前段背部凸台顶部 |
| 3 | `dorsal_fin_tip` | `-0.356391` | `-0.000400` | `+0.088372` | 尾部上舵尖端 |
| 4 | `ventral_fin_tip` | `-0.323280` | `+0.000002` | `-0.069409` | 尾部下舵尖端 |
| 5 | `port_fin_tip` | `-0.355800` | `+0.078581` | `+0.010195` | 尾部左舵尖端 |
| 6 | `starboard_fin_tip` | `-0.355798` | `-0.078581` | `+0.009338` | 尾部右舵尖端 |

### 1.3 深度学习训练与数据设定

- **合成数据集（`scripts/generate_isaac_dataset.py`）**：Isaac Sim 6.0.1 RTX 原生 `1920×1080` + 平面视窗双层 Snell 重映射；训练集 `423` 张、验证集 `76` 张、未见评测集 `96` 张（无标记 `48` 对 + AprilTag `48` 对），训练/验证/评测集之间解码 BGR SHA-256 重叠为 **`0`**；通过 Möller-Trumbore 射线求交标注真实 3D 自遮挡可见性（`v=2` 未遮挡、`v=1` 实体自遮挡、`v=0` 视野外）。
- **Stage-1 粗框检测（`scripts/train_yolo_pose.py`）**：
  - 模型：`YOLO11n-Pose`，`imgsz=960`，`epochs=60`，`batch=16`，`pose=16.0`
  - **关键约束**：强制 `fliplr=0.0, flipud=0.0`（禁止水平/垂直镜像以保持 3D 左右舵与上下舵手性），`mosaic=0.4`, `degrees=10.0`, `scale=0.35`, `hsv=(0.02, 0.35, 0.35)`；验证集 Pose mAP50 = `0.952`。
- **Stage-2 高分辨率 ROI-DSNT 亚像素关键点网络（`scripts/train_tro_roi_net.py`）**：
  - 输入：保长宽比 `2:1` 裁剪 `384 × 192`（训练期 `pad_scale ∈ [1.22, 1.58]`、中心抖动 `±8% / ±10%`，70% 概率叠加水下退化增强 `severity ∈ [0.45, 1.35]`）
  - 骨干与输出：`ResNet34` + Stride-2 FPN（输出 `192 × 96` 空间概率图，`temperature=16.0`），通过 Differentiable Spatial-Softmax（DSNT）输出亚像素坐标 `uv_norm`、各向异性空间标准差 `(std_u, std_v)` 与峰值概率 `peak_prob`
  - 优化器与损失：`AdamW (lr=9e-4, wd=1e-4)` + `CosineAnnealingLR (90 epochs, eta_min=2e-5)`，`batch=32`，AMP 混合精度；总损失 `L = 2.2·L1(v=2) + 0.30·Anisotropic_NLL(v=2) + 0.20·KL_Heatmap(σ=0.016, v=2) + 0.25·ReLU(0.095 - std)(v=1)`。

### 1.4 水动力 EKF、标定与合作标记参数

| 模块 | 关键参数 | 设定值 |
| :--- | :--- | :--- |
| **Fossen 6-DoF EKF** (`hydro_ekf.py`) | 质量与转动惯量 (`m, Ixx, Iyy, Izz`) | `6.736 kg`, `0.014, 0.245, 0.245 kg·m²`（先验，待实测） |
| | 附加质量 (`X_udot..N_rdot`) | `0.42, 5.85, 5.85 kg`; `0.004, 0.180, 0.180 kg·m²` |
| | 线性 / 二次阻尼 (`6-DoF`) | `(1.2, 8.5, 8.5, 0.08, 1.4, 1.4)` / `(2.6, 38.0, 38.0, 0.15, 3.2, 3.2)` |
| | 浮心-重心垂向距 `BG_z` / 积分子步 | `0.012 m` / `100 Hz RK2` + 12×12 中心差分精确离散雅可比 |
| | 过程噪声 PSD / 马氏门控 / 重锁 | `q_vel=0.28²dt, q_omg=1.10²dt` / `gate=5.5σ` / 3 帧轨迹一致性重锁 |
| **ChArUco 标定** (`calibration_charuco.py`) | 棋盘规格 / 字典 | `7×5`，方格 `80.0 mm`，ArUco `60.0 mm`（`DICT_4X4_50`），支持双面背靠背联合平差 |
| **AprilTag 参考** (`apriltag_pose.py`) | 布局与尺寸 | `tag36h11`（ID `0..3`），`76 mm` 贴于前/后灰色不透明段左右两侧（避开中间亚克力管） |

---

## 二、 核心可视化图片与最新仿真评测结果

> **评测边界声明**：下表全部指标来自 **Isaac Sim 6.0.1 RTX 原生 `1920×1080` 仿真渲染**（48 帧未见 3D 运动学轨迹），全部对比分支严格零状态共享、零跨分支借用。仿真结果不可直接外推为真机指标，真机需在实拍标定与同步测偏后独立验证。

### 2.1 无标记三阶段升级对比（清水 / 同族合成降质 / 未见 OOD 流）

数据来源：[`docs/results/tro_markerless_upgrade_results.json`](docs/results/tro_markerless_upgrade_results.json)

| 评测场景与管线 | 双目/单目/未解 | Mean Pos (已解帧) | Med Pos | Pitch/Yaw | Mean Roll | Med Roll | Med SO(3) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **A1. AprilTag + Snell (1080P 合作参考)** | 48 / 0 / 0 | 77.21 mm *(前15帧远距斜视单标)* | **7.99 mm** | 12.67° | 10.15° | **0.22°** | **0.33°** |
| **A2. V1 YOLO + 双目普通针孔 (无折射)** | 32 / 0 / 16 | 290.55 mm | 306.82 mm | 12.18° | 15.60° | 17.14° | 26.17° |
| **A3. V1: 全图 YOLO + Snell (基线)** | 43 / 0 / 5 | 30.93 mm | 20.03 mm | 2.88° | 14.32° | 16.65° | 17.84° |
| **A4. V2: ROI-DSNT + Snell (冷启动, 无 CAD)** | 43 / 0 / 5 | 20.68 mm | **6.52 mm** | 0.79° | 2.96° | **1.64°** | **2.11°** |
| **A5a. V2+: ROI-DSNT + ZBuf-CAD (冷启动)** | 43 / 0 / 5 | **17.94 mm** | **6.52 mm** | **0.70°** | **2.95°** | **1.64°** | **2.11°** |
| **A5b. V2+: ROI-DSNT + ZBuf-CAD (自历史纯视觉)** | 43 / 5 / 0 | 47.29 mm *(含5帧单目)* | 6.85 mm | 0.89° | 3.23° | 1.80° | 2.27° |
| **A6. V2+ Full: ROI-DSNT + ZBuf-CAD + EKF** | 43 / 4 / 1 | **18.17 mm** | **6.41 mm** | **0.81°** | 5.97° | 4.62° | 4.85° |
| **B1. 同族合成降质: V1 全图 YOLO + Snell** | 21 / 0 / 27 | 67.40 mm *(全41帧 84.45 mm)* | 38.85 mm | 3.88° | 17.72° | 19.35° | 20.69° |
| **B2a. 同族合成降质: V2+ 冷启动** | 33 / 0 / 15 | **24.37 mm** | **8.97 mm** | **0.87°** | **4.61°** | **2.03°** | **2.83°** |
| **B2b. 同族合成降质: V2+ 自历史纯视觉** | 41 / 7 / 0 | 42.56 mm | 11.74 mm | 1.05° | 4.85° | 2.69° | 3.51° |
| **B3. 同族合成降质: V2+ Full + EKF** | 40 / 3 / 5 | **28.75 mm** | **9.34 mm** | **1.05°** | 7.00° | 5.07° | 5.21° |
| **C1. 未见 OOD 流\*: V1 全图 YOLO + Snell** | 43 / 0 / 5 | 33.06 mm | 23.03 mm | 3.37° | 13.87° | 15.48° | 17.11° |
| **C2. 未见 OOD 流\*: V2+ Full + EKF** | 35 / 6 / 7 | **17.12 mm** | **9.69 mm** | **0.86°** | **8.49°** | **6.60°** | **6.62°** |

> \* 未见 OOD 流：黄褐色泥沙偏色 + 径向暗角 + 顶光炫斑 + 水平运动模糊 + JPEG `Q=28` 块压缩（训练阶段从未出现）。
> 另有基础闭环与 7 帧 Cam1 置黑遮挡消融完整 JSON 见 [`docs/results/sim_closed_loop_results.json`](docs/results/sim_closed_loop_results.json)（V1+EKF 7 帧黑屏窗误差由纯视觉 `109.65 mm` 降至 `88.80 mm`，全序列中位 `18.51 mm`）。

### 2.2 核心结果图集

#### (1) ROI-Zoom DSNT + Z-Buffer 前表面 CAD 轮廓精修展示
![ROI-DSNT + Z-Buffer CAD 轮廓展示](docs/figures/tro_roi_cad_showcase.png)

#### (2) 无标记三阶段升级与浑水 / 未见 OOD 对比曲线
![T-RO 无标记升级曲线](docs/figures/tro_markerless_upgrade_curves.png)

#### (3) 基础闭环轨迹与 7 帧单目遮挡消融曲线 & 双目叠加图
![基础闭环曲线](docs/figures/sim_closed_loop_curves.png)

| 无标记双目 Snell 重投影叠加 | AprilTag 合作标记双目叠加 |
| :---: | :---: |
| ![无标记双目叠加](docs/figures/sim_closed_loop_overlay.png) | ![AprilTag 双目叠加](docs/figures/sim_apriltag_overlay.png) |

#### (4) 水池 CAD、错位双机覆盖率与折射几何示意
| FD-UAC-01 双机视场与 `≥2°` 视差覆盖图 | 拖曳水池与顶部拖杆支座 CAD 拆解图 |
| :---: | :---: |
| ![双机覆盖率](docs/figures/fduac01_tank_coverage.png) | ![水池 CAD 渲染](docs/figures/towing_tank_cad_render.png) |

| 双相机水下折射 3D 光路示意 | 双相机 2D 折射投影对比 |
| :---: | :---: |
| ![3D 折射光路](docs/figures/preview_3d_refraction.png) | ![2D 投影对比](docs/figures/preview_dual_cam_2d.png) |

#### (5) Isaac Sim 6.0 RTX 数字孪生视图与可打印标定板
| Isaac Sim 水池全景 | Cam1 仿真视角 | Cam2 仿真视角 |
| :---: | :---: | :---: |
| ![全景](docs/figures/isaac_remus_overview.png) | ![Cam1](docs/figures/isaac_remus_cam1.png) | ![Cam2](docs/figures/isaac_remus_cam2.png) |

<details>
<summary>展开查看：可打印 80 mm 防水 ChArUco 标定板（整图 600×440 mm，打印后须钢尺复测格宽）</summary>

![ChArUco 7x5 80mm](docs/figures/printable_charuco_7x5_80mm.png)
</details>

---

## 三、 核心算法与模块架构

```text
src/auv_tank_pose/
├── refractive_stereo.py    # 1. Flat/Dome-Port 双层 Snell 折射几何、RGB-D 折射重映射与多/单目折射 PnP
├── tro_markerless_pose.py  # 2. 三阶段无标记 6D 位姿（YOLO 粗框 -> ROI-DSNT 亚像素+不确定度 -> 3D 遮挡剔除 + Z-Buffer CAD 轮廓精修）
├── hydro_ekf.py            # 3. Fossen 6-DoF 水动力 SE(3) 右误差状态 EKF（100 Hz RK2 + 中心差分离散雅可比 + SO(3) 切空间重置 + 3 帧重锁）
├── calibration_charuco.py  # 4. 单/双面背靠背防水 ChArUco 双机折射联合平差与世界系锚点配准
└── apriltag_pose.py        # 5. 4 枚无重叠侧面 tag36h11 跨视角 Snell 折射 6D 位姿解算
```

### 核心算法亮点与工程防呆机制（9/9 自动化回归测试通过）

1. **精确双层 Snell 折射与奇异安全三角化（[`refractive_stereo.py`](src/auv_tank_pose/refractive_stereo.py)）**
   - 空气畸变矫正 + `Air → Glass → Water` 解析/牛顿迭代正反投影，往返闭合误差 **`4.69e-13 px`**；对相机后方与壳体内部点严格返回 `valid=False / NaN`。
   - RGB-D 针孔到平面视窗重映射采用 `float32` 缓存射线网格与前景深度不连续保护（`0` 漏列）；共线/平行射线三角化安全返回 `(NaN, inf)`。
2. **三阶段无标记 6D 位姿与证据门控（[`tro_markerless_pose.py`](src/auv_tank_pose/tro_markerless_pose.py)）**
   - **三层当前帧证据门控**：结合 ROI 边缘梯度、DSNT 热图峰值概率与空间标准差，在空图与 10 组随机噪声图上（即便提供先验位姿）误报率为 **`0`**。
   - **精确 3D 自遮挡与前表面 Z-Buffer CAD 精修**：向量化 Möller-Trumbore 射线求交仅剔除被不透明首尾段遮挡的关键点；CAD 轮廓匹配基于正面剔除 + 画家算法三角面 ID Z-Buffer + 射线-三角面精确求交，确保 `0` 背面穿透点，并验证总代价非增后才接受更新。
3. **水动力 SE(3) 误差状态 EKF（[`hydro_ekf.py`](src/auv_tank_pose/hydro_ekf.py)）**
   - 对 100 Hz RK2 名义传播器做中心差分求取精确 `12×12` 离散雅可比 `F_d(dt)`；严格满足 `dt=0` 零协方差增长；更新后执行 $SO(3)$ 右雅可比切空间协方差重置 $P \leftarrow G P G^T$；单目降级时沿水下观测视线构造各向异性位置协方差；异常跳变需通过 3 帧平滑轨迹一致性才允许重锁（对抗测试 `3/3` 全部拦截）。
4. **防误覆水下标定与 RTSP 防冻帧采集（[`calibration_charuco.py`](src/auv_tank_pose/calibration_charuco.py)、[`capture_rtsp_dual_fduac01.py`](scripts/capture_rtsp_dual_fduac01.py)）**
   - `--self_test` 隔离写入 `/tmp`，显式标记 `world_frame`（`tank_world` vs `cam1_optical_unanchored`），指定世界系锚点板未检出时直接报错禁止静默回退；双路 RTSP 通过 `StereoPairGate` 防止冻帧重复落盘。

---

## 四、 Clone、快速验证与 PR 指南

### 1. 安装核心包并运行零数据依赖自检
```bash
git clone https://github.com/6615/auv-tank-pose.git
cd auv-tank-pose
pip install -e .
# 如需运行标定/视觉/网络模块，按需安装：opencv-contrib-python torch torchvision ultralytics trimesh matplotlib
```

无需下载仿真数据集或模型权重，即可直接运行以下独立验证脚本：
```bash
# 1) 5.28×3.52×1.28 m 水池双机 Snell 折射 vs 普通针孔数值对比（0.5 px 噪声）
python scripts/demo_dual_cam_pose_synthetic.py

# 2) 双相机水下 ChArUco 折射联合标定自检（输出隔离至 /tmp）
python scripts/calibrate_dual_charuco.py --self_test

# 3) FD-UAC-01 视场覆盖率与视差条件分析
python scripts/analyze_fduac01_coverage.py

# 4) 双路 RTSP 防冻帧去重采集自检
python scripts/capture_rtsp_dual_fduac01.py --self_test_freeze
```

### 2. Review 与 PR 建议切入点
欢迎重点 review 并提 PR 改进以下方向：
- `src/auv_tank_pose/tro_markerless_pose.py`：ROI-DSNT 网络结构、不确定度权重映射、Z-Buffer CAD 轮廓步长/采样效率优化
- `src/auv_tank_pose/hydro_ekf.py`：强制横滚机动下的过程噪声/回复力矩自适应调参（消除约 `2.5°~3°` 滤波横滚相位滞后）
- `src/auv_tank_pose/refractive_stereo.py` & `calibration_charuco.py`：实拍有畸变镜头的折射联合标定数值稳定性与真机部署接口
- `scripts/train_*.py`：数据增强策略（特别是针对未见 OOD 域偏移的鲁棒性）
