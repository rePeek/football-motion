# Nix + Git Submodule + uv

## 职责

- Nix Flake：Python 3.11、uv、编译工具和NixOS运行库。
- `third_party/ProtoMotions`：官方Git Submodule，固定v3.3提交 `13de0cccd06f53ce5c9cf9ec7d1932c7da73610f`，不修改上游源码。
- 根目录`pyproject.toml`与`uv.lock`：Python依赖。
- 根目录`.venv`：唯一Python环境，不在子模块中创建环境。

## 首次安装

```sh
git submodule update --init
# 子模块固定的提交含官方v3.3代码
git -C third_party/ProtoMotions lfs install --local
git -C third_party/ProtoMotions lfs pull
nix develop
uv sync --locked
```

`flake.nix`和`flake.lock`尚未加入Git时，可用`nix develop path:.`；正常跟踪后使用`nix develop`，避免把整个工作目录作为Nix源复制。

`uv.lock`锁定CUDA 12.4的PyTorch 2.6.0，以及官方Newton 1.0.0、MuJoCo 3.5.0、MuJoCo Warp 3.5.0.2、Warp 1.12.0等依赖。CPU/GPU实际可用性需要运行以下检查，而不只是看安装成功。

## 运行（无需激活，适用于Nushell）

进入Nix开发环境后，在根目录执行：

```sh
uv run --locked python -c "import protomotions, newton, mujoco; print(protomotions.__file__); print(mujoco.__version__)"
uv run --locked python -c "import torch; print(torch.__version__, torch.cuda.is_available()); print(torch.ones(4, device='cuda').sum())"
uv run --locked python -m unittest discover -s tests -v
# 示例文件已生成，重跑需换一个不存在的输出路径
uv run --locked python tools/export_motion.py data/interim/0886_ballcontrol_idle_000.npz data/interim/check.motion
```

运行官方脚本时，切到子模块目录但指定根项目：

```sh
cd third_party/ProtoMotions
uv run --project ../.. --locked python protomotions/train_agent.py --simulator newton --robot-name amp --experiment-path examples/experiments/mimic/mlp.py --help
```

没有完成训练配置、回放和质量验收前，不能把导出成功等同于训练就绪。

## 本机验证结果

- 根环境Python 3.11.18；可编辑源码路径为third_party/ProtoMotions/protomotions。
- PyTorch 2.6.0+cu124，CUDA可用；RTX 4060 Ti 16GB上的张量计算通过。
- Newton 1.0.0、MuJoCo 3.5.0、MuJoCo Warp 3.5.0.2、Warp 1.12.0导入通过；Warp识别cuda:0。
- 官方v3.3 tag的Python包元数据版本仍为3.1.0，这是上游声明，未修改。
- LFS拉取完成（0个未物化指针）；子模块工作区干净。
- 10项项目单元测试、官方训练入口带完整参数的--help通过，子模块内没有.venv。
- 单片.motion保存/重载通过，关节范围超界样本0；接触、回放和实际训练仍未验收。
- dm-control导入可出现缺少Wayland客户端库的GLFW警告，未阻塞当前无窗口导出；图形窗口尚未验证。

## 升级

切换新的官方tag/commit后，在根目录重新执行`uv add -r third_party/ProtoMotions/requirements_newton.txt`和`uv sync`，检查模型接口、锁文件与测试。官方requirements导入到根项目的约束不会随子模块自动改变。

提交`.gitmodules`、子模块指针、`pyproject.toml`、`uv.lock`、`flake.nix`、`flake.lock`；不要提交`.venv`、日志或checkpoints。
