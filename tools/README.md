# 工具

## 当前入口

| 任务 | 脚本 |
|---|---|
| GLB→NPZ | `prepare_motion.py`（Blender执行） |
| NPZ→原生motion | `export_motion.py` |
| 检查动作 | `check_motion.py` |
| 原始GLB连续预览 | `review_raw_glb.py` |
| ASE LLC实验训练 | `train_ase.py`（参数在`configs/training/llc.yaml`） |
| 更新当前统计 | `report_motion_coverage.py` |

```sh
uv run --locked python tools/check_motion.py data/interim/movement/1102_turn_45.motion --native-fk
uv run --locked python tools/check_motion.py --all
```

`--fidelity-bound`可额外计算当前姿态与原生角域的距离下界，但不是物理可行性判据。

其余文件为共用模块：模型派生、GLB读取、接地、关节坐标、FK、打包和有界拟合。一次性迁移、旧重试、历史对比和重复诊断脚本已删除。数据与训练状态不因本次代码整理而改变。
