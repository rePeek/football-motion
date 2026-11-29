# Football Motion

将原始足球动画转换为可训练的AMP人体动作。当前使用ProtoMotions原生AMP：**15刚体、36驱动DoF，Z-up/+X-forward**。

## 当前目录

```text
third_party/ProtoMotions/     官方v3.3 Git Submodule，源码不修改
data/raw/                    原始动画GLB和源骨架，直接平铺、只读
data/rigs/                   从XML生成的skeleton.json和skeleton.hpp
data/interim/                10个动作类别目录，每条只保留一套当前文件
data/training/motions/       已验收.motion，目前为空
configs/training/            ASE/Mimic实验配置
tools/                       数据准备、检查、预览、训练入口及共用模块
tests/                       数据、运动学、训练三组回归测试及Blender验证
docs/                        文档目录
.venv/                       根目录唯一uv环境，不提交
pyproject.toml / uv.lock      Python依赖及锁文件
flake.nix / flake.lock        NixOS系统依赖及锁文件
```

人体定义直接读取 `third_party/ProtoMotions/protomotions/data/assets/mjcf/amp_humanoid.xml`，控制配置使用上游 `protomotions/robot_configs/amp.py`。Git Submodule固定版本，项目不再复制维护模型定义。`data/rigs/` 只保存XML派生结果，测试会校验它与当前上游XML一致。

环境安装和验证步骤见 [docs/environment.md](docs/environment.md)。运行前进入 `nix develop`，再使用 `uv run --locked`，无需手动激活虚拟环境。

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
  --xml third_party/ProtoMotions/protomotions/data/assets/mjcf/amp_humanoid.xml \
  --output /tmp/football-motion-rig-check

blender -b --python-exit-code 1 --python tools/prepare_motion.py -- \
  data/raw/CLIP.glb data/interim/movement/CLIP.npz

uv run --locked python tools/export_motion.py \
  data/interim/movement/CLIP.npz data/interim/movement/CLIP.motion

uv run --locked python -m unittest discover -s tests -v
blender -b --python-exit-code 1 --python tests/validate_motion.py
```

`.motion`导出报告为 `CLIP.motion.json`，不覆盖候选动作的 `CLIP.json`。

模型及第三方资产许可见Submodule中的 `LICENSE.md` 和 `legal/`，不再在根项目复制。

## 当前状态

当前1444条动作：1038条运动学候选、288条旧保真约束冲突、118条未解决，尚无正式训练验收动作。统计与约束见 [docs/motion_coverage.md](docs/motion_coverage.md)。

候选.motion保留局部旋转作审计；实际训练前使用pack_hinge_library.py打包官方.pt，避免上游的全关节exp-map插值假设。来源分类、接触标注、充分训练后的质量评估和足球任务仍待完成。

目标为 **ASE LLC 的运动能力覆盖与物理可用性**，不追求旧5°保真门槛100%通过。训练使用前仍需物理与语义验收。预览用法见 [docs/raw_glb_review.md](docs/raw_glb_review.md)。

每条动作只保留一套当前文件，无repair/continuous后缀、无备份。来源与处理历史在同名JSON，当前索引为docs/motion_coverage.json。原始GLB保留1452条，Celebration和Special共8条不进入当前动作集。

类别目录：movement、ball_control、pass、high_pass、shot、trap、sliding、trip_recovery、deflect、interfere。目录表示动作类别，不表示检查是否通过。

