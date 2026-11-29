# Football Motion

将原始足球动画转换为可训练的AMP人体动作。当前使用ProtoMotions原生AMP：**15刚体、36驱动DoF，Z-up/+X-forward**。

## 当前目录

```text
model/                       原版物理模型XML、控制配置、许可与来源记录
data/raw/                    原始动画GLB和源骨架，直接平铺、只读
data/rigs/                   从XML生成的skeleton.json和skeleton.hpp
data/interim/                候选动作.npz及同名.json，直接平铺
data/training/motions/       已验收.motion，目前为空
configs/training/            训练配置预留
tools/                       数据准备工具
tests/                       回归测试
docs/                        文档目录
```

`model/control.py` 是原版控制配置快照，不是独立入口。`model/provenance.json` 保存上游提交、原始路径和文件指纹，固定提交为 `13de0cccd06f53ce5c9cf9ec7d1932c7da73610f`。目录名不绑定框架名称或模型版本。

## 数据流程

1. 原GLB完整XYZ根运动和姿态 → AMP36候选NPZ。
2. 验证关节范围、速度连续性、脚盒接触；膝肘不做单轴投影。
3. 导出原生RobotState `.motion`，验证MotionLib加载、回放和短时训练。
4. 验收后才发布到训练目录。

每条动作的来源和质量状态保存在同名JSON中，不另设全局清单目录。

## 命令

从项目根目录执行；已有输出拒绝覆盖：

```sh
# 骨架结果已位于data/rigs，复现时选择新的空输出目录
python3 tools/amp_pipeline.py generate \
  --xml model/amp_humanoid.xml --output /tmp/football-motion-rig-check

blender -b --python-exit-code 1 --python tools/prepare_motion.py -- \
  data/raw/CLIP.glb data/interim/CLIP.npz

# 需要配置好固定版本的框架环境，尚未完成此步骤的执行验证
PYTHONPATH=/path/to/framework-checkout python tools/export_motion.py \
  data/interim/CLIP.npz data/interim/CLIP.motion

python3 -m unittest discover -s tests -v
blender -b --python-exit-code 1 --python tests/validate_motion.py
```

`.motion`导出报告为 `CLIP.motion.json`，不覆盖候选动作的 `CLIP.json`。

重新提取原版模型：`python3 tools/import_robot.py --checkout /path/to/framework-checkout --output NEW_EMPTY_DIRECTORY`。

## 当前状态

已有原版骨架和单片候选。`.motion`导出接口已实现，但尚未在torch/dm_control/mujoco及完整框架环境中执行回归。关节限位、接触、运动库加载、回放与短时训练未全部通过，暂无已验收训练动作。

原始动作分类、批处理和足球专项任务仍待完成；先验证纯人体运动跟踪。已删除的参考仓库和历史实验目录不属于运行或测试依赖，不会自动恢复。

