# 环境与运行

项目根目录只有一个uv管理的`.venv`。Nix提供系统库，模型及框架来自固定版本的ProtoMotions子模块，不修改上游源码。

## 安装

```sh
git submodule update --init --recursive
git -C third_party/ProtoMotions lfs pull
nix develop
uv sync --locked
```

根项目仅声明torch、numpy、protomotions[newton]，不导入额外requirements文件。

## 验证

在Nix开发环境中，从项目根目录执行：

```sh
uv run --locked python -c "import torch; print(torch.cuda.is_available()); print(torch.ones(4, device='cuda').sum())"
uv run --locked python -m unittest discover -s tests -q
```

当前本机：Python 3.11、PyTorch 2.6.0+cu124、Newton 1.0.0、Warp 1.12.0，RTX 4060 Ti 16GB。回归测试及短时Mimic训练已运行，不代表动作或ASE LLC已验收。

## 常见问题

- 图形窗口缺少XRender或Wayland库：退出旧shell，重新进入`nix develop`；仅运行uv sync不会刷新系统库。
- Triton找不到`/sbin/ldconfig`：flake已设置`TRITON_LIBCUDA_PATH=/run/opengl-driver/lib`。
- 检查依赖时显式指定根环境：`uv pip check --python .venv/bin/python`。
- 预览和诊断的临时运行产物放在`/tmp`，不创建runs目录或备份。

更新依赖后运行`uv lock`、`uv sync --locked`并重新执行测试。不要提交`.venv`、日志或checkpoint。
