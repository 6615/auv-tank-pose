# 外部资产清单、校验与获取说明（WP3）

本仓库仅提交轻量级源码、配置、测试与评测结果 JSON/图表，**不包含** 大体积仿真数据集、模型权重及原始 CAD/厂商资料（由 `.gitignore` 屏蔽）。

## 一、 资产总览（路径均相对于仓库根目录）

| 资产 | 期望路径 | 消费方 | 实测大小 | SHA-256（单文件实测） | 许可 / 再分发状态 |
| :--- | :--- | :--- | ---: | :--- | :--- |
| REMUS 度量外壳网格 | `datasets/models/REMUS_metric_outer.obj` | 回归 1/6、CAD 精修、评测、数据生成 | 3.18 MB (`3,183,198 B`) | `329d9fec3d6c10459daaf847fd22b2b0140aa00021383267cc9b59c10f9b43aa` | 待所有者确认（§6.2） |
| REMUS USD（无标签） | `datasets/models/REMUS_metric.usd` | 数据生成、`build_remus_apriltag_usd.py` | 1.14 MB (`1,136,274 B`) | `de576d733d249b3a5c06141874ec37a343db715b4bf87e8dcbaa6bdcffa26ec7` | 待所有者确认（§6.2） |
| REMUS USD（含 AprilTag） | `datasets/models/REMUS_with_apriltags.usd` | 数据生成（`eval_apriltag`） | 1.16 MB (`1,156,512 B`) | `65a81f919e0fcd2d3ffce35a9c1f5753534808f9372d5a74e3de77ef170030b3` | 可由 `scripts/build_remus_apriltag_usd.py` 生成 |
| 48 帧仿真评测轨迹 | `datasets/sim_eval_traj/`（194 文件） | 回归 5/6/9、两份评测脚本 | 178.95 MB | 打包后由 `make_asset_manifest.py` 填入 | 待所有者确认并上传 Release |
| YOLO-Pose 训练集 | `datasets/remus_yolo_pose/`（1002 文件） | 回归 9、双模型训练脚本 | 81.99 MB | 打包后由 `make_asset_manifest.py` 填入 | 待所有者确认并上传 Release |
| 训练好的 YOLO11n-Pose 权重 | `weights/remus_yolo11n_pose_best.pt` | 回归 5/6、两份评测脚本 | 5.70 MB (`5,704,833 B`) | `fa264f604b68221f234e8d0d111d72506b2658b40c9e8f285a342a54e4162f20` | Ultralytics 衍生权重（AGPL-3.0） |
| 训练好的 ROI-DSNT 权重 | `weights/remus_tro_roi_dsnt_best.pt` | 回归 5/6、`evaluate_tro_markerless_upgrade.py` | 95.68 MB (`95,678,162 B`) | `eed1c909e1772bd56947b1bd62690f3fd9b94b531eb4ce581f04a838f61819bd` | 待所有者确认（§6.2） |
| YOLO11n-Pose 预训练底座 | `weights/yolo11n-pose.pt` | `scripts/train_yolo_pose.py` | 6.26 MB (`6,255,593 B`) | `869e83fcdffdc7371fa4e34cd8e51c838cc729571d1635e5141e3075e9319dc0` | Ultralytics 官方（AGPL-3.0，训练时默认联网自动下载） |
| 龙门架尺寸图 *(仅本地原始件)* | `docs/raw_inputs/01_gantry_envelope_diagram.jpg` | 回归 1、配置参数出处 | 194 KB (`194,344 B`) | `32045d54a036385bb707d7177ccdcf347d8736f00e2f9feb362ec91f1e8a703e` | **不公开上传**（待所有者确认） |
| REMUS 原始 STL *(仅本地原始件)* | `docs/raw_inputs/02_REMUS_raw.stl` | 回归 1、度量网格来源 | 5.50 MB (`5,496,384 B`) | `4b3d7aeb140dd3a672d27618c577acabadbb759028465d61e5758f83a32fd747` | **不公开上传**（待所有者确认许可） |
| 相机数据表 *(仅本地原始件)* | `docs/raw_inputs/03_camera_FD-UAC-01_datasheet.jpg` | 配置参数出处 | 196 KB (`196,089 B`) | `34f60c72eb0b5b359c4467ab3e689967fc777c1df3f09b2cebebec46ae` | **厂商版权，不公开再分发** |
| 水池总成 STL *(仅本地原始件)* | `docs/raw_inputs/04_Towing_Tank_Upgrade_raw.stl` | 回归 1、水池尺寸来源 | 15.84 MB (`15,837,884 B`) | `4215569ea195563204ab1f641ceb810c47f76d6283a69931577df08ba77d19c6` | **不公开上传**（待所有者确认） |

> 注：配置中 `towing_facility_mesh_path` 当前无代码引用，无需发布。

---

## 二、 度量网格几何规范与校验（WP3.5）

`datasets/models/REMUS_metric_outer.obj` 由 `02_REMUS_raw.stl` 经单位缩放（mm → m，即 `× 0.001`）与视觉本体坐标系对齐（`+X` 朝机首、`+Y` 朝左舷、`+Z` 朝背部凸台、外壳外表面水密提取）生成；带标签 USD 可直接通过 `scripts/build_remus_apriltag_usd.py` 生成。

获取度量网格后，运行以下命令核验长度（`0.778428 m`）、主筒直径（`0.114570 m`）、排水体积（`6.736042 L`）及 7 关键点表面残差（`< 0.05 mm`，实测 `0.000638 mm`）：
```bash
python scripts/verify_metric_mesh.py
```

---

## 三、 资产打包与一键拉取校验

### 所有者打包与发布清单（`scripts/make_asset_manifest.py`）
```bash
python scripts/make_asset_manifest.py \
  --name sim_eval_traj \
  --src /path/to/datasets/sim_eval_traj \
  --out_archive /tmp/sim_eval_traj.tar.gz \
  --url https://github.com/6615/auv-tank-pose/releases/download/v0.2.0/sim_eval_traj.tar.gz \
  --extract_to datasets/
```
生成的 `.tar.gz` 采用确定性成员排序与 `mtime=0 / uid=gid=0`，确保重复打包 SHA-256 完全一致。

### 使用者一键拉取与校验（`scripts/fetch_assets.py`，仅依赖 Python 标准库）
```bash
# 拉取并校验 assets/manifest.json 中的全部资产
python scripts/fetch_assets.py

# 仅拉取指定项（重复运行将自动跳过已校验资产；损坏任意字节将被检出报错）
python scripts/fetch_assets.py --only sim_eval_traj --only remus_metric_outer_obj
```
