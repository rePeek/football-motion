# Football Motion

将原始足球动画转换为可训练的AMP人体动作。当前使用ProtoMotions原生AMP：**15刚体、36驱动DoF，Z-up/+X-forward**。

## 当前目录

```text
third_party/ProtoMotions/     官方v3.3 Git Submodule，源码不修改
data/raw/                    原始动画GLB和源骨架，直接平铺、只读
data/rigs/                   从XML生成的skeleton.json和skeleton.hpp
data/interim/                候选动作.npz及同名.json，直接平铺
data/training/motions/       已验收.motion，目前为空
configs/training/            训练配置预留
tools/                       数据准备工具
tests/                       回归测试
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
  data/raw/CLIP.glb data/interim/CLIP.npz

uv run --locked python tools/export_motion.py \
  data/interim/CLIP.npz data/interim/CLIP.motion

uv run --locked python -m unittest discover -s tests -v
blender -b --python-exit-code 1 --python tests/validate_motion.py
```

`.motion`导出报告为 `CLIP.motion.json`，不覆盖候选动作的 `CLIP.json`。

模型及第三方资产许可见Submodule中的 `LICENSE.md` 和 `legal/`，不再在根项目复制。

## 当前状态

根目录uv环境已安装，官方v3.3源码可编辑导入、Newton/MuJoCo导入、PyTorch CUDA计算、Warp GPU初始化及10项本地测试均通过。根项目只声明torch、numpy及protomotions[newton]，不导入额外requirements。单片38帧 `.motion` 已导出并重载验证，36DoF范围检查无超界。接触、运动库回放与短时训练尚未验收，暂无已验收训练动作。

原始动作分类、批处理和足球专项任务仍待完成；先验证纯人体运动跟踪。已删除的参考仓库和历史实验目录不属于运行或测试依赖，不会自动恢复。

