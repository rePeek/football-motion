# 数据准备工具

从项目根目录执行，当前目标为ProtoMotions原生AMP（15刚体、36DoF）。

- `import_robot.py`：提取固定版本的物理模型、控制配置和许可证，默认输出到model。
- `amp_pipeline.py generate`：从XML生成参考骨架，当前结果在data/rigs。
- `amp_pipeline.py inventory`：可选的临时数据盘点，不是运行依赖，不自动创建全局清单目录。
- `motion_glb.py`：GLB读取、插值、FK和参考轴转换的公共实现。
- `prepare_motion.py`：Blender Python入口，读取data/rigs/skeleton.json，把原GLB转换为指定的.npz及同名.json文件。
- `export_motion.py`：读取model/amp_humanoid.xml，通过根目录 `uv run --locked` 导出RobotState `.motion`及 `.motion.json` 报告；单片保存/重载已验证，接触和训练验收未完成。

原始数据和中间动作分别平铺在data/raw和data/interim。工具不创建模型/样片子目录，不依赖已删除的参考仓库、外观或实验产物。
