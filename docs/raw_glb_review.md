# 预览动作

## 原始GLB连续看

从项目根目录启动独立Blender窗口：

```sh
blender --factory-startup --python tools/review_raw_glb.py -- --subset remaining
```

`remaining`显示当前406条待处理动作；改成`--subset conflicts`只看288条旧保真冲突动作。

在3D视图按N，打开 **Football** 页签：
- **Auto review** 自动连看，默认每条5秒，可调整。
- **Previous / Next** 或PageUp / PageDown切换；空格暂停/继续。
- 列表可按名称筛选，每次只加载一条。

原始GLB没有完整球员皮肤，显示原骨架及辅助连接线。脚本替换的是新窗口的预览场景，不修改GLB；不要在未保存的工作场景中运行。

## 当前AMP动作

```sh
uv run --locked python third_party/ProtoMotions/examples/motion_libs_visualizer.py \
  --motion_files data/interim/movement/1102_turn_45.motion \
  --robot amp --simulator newton
```

窗口按R切换库内下一条；单条motion只会循环。多个参数表示并排比较，不是播放列表。预览不是物理控制验收。
