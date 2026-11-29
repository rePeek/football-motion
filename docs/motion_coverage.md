# 当前动作数据

原始GLB 1452条；当前1444条，按10类保存在data/interim。
运动学候选1038条，旧保真冲突288条，未解决118条。尚无正式训练验收动作。

autogen全部属于Movement（用户确认）；其余类别来自文件名，尚未逐条核实。Celebration和Special已排除，原始GLB保留。

| 目录 | 总数 | 候选 | 旧保真冲突 | 未解决 |
|---|---:|---:|---:|---:|
| ball_control | 90 | 46 | 40 | 4 |
| deflect | 56 | 10 | 40 | 6 |
| high_pass | 30 | 2 | 22 | 6 |
| interfere | 14 | 6 | 6 | 2 |
| movement | 1016 | 850 | 86 | 80 |
| pass | 74 | 42 | 20 | 12 |
| shot | 34 | 14 | 18 | 2 |
| sliding | 12 | 0 | 12 | 0 |
| trap | 80 | 50 | 24 | 6 |
| trip_recovery | 38 | 18 | 20 | 0 |

## 文件与约束

- 每条只有一套同名NPZ、motion及各自JSON，无实验后缀和备份。来源、哈希、处理状态及诊断证据在同名JSON；motion_coverage.json是可重新生成的当前索引。
- 原生AMP：15刚体、36 DoF，XYZ hinge坐标及其导数，不是exp-map。训练前用pack_hinge_library.py打包官方.pt，省略会触发上游exp-map插值的lrs缓存。
- 接地offset只作整片平移以保留腾空；supported仅适用于确认全程支撑的片段。
- 原生限位保持不变。旧5°/1cm保真门槛仅作诊断，冲突不等于动作物理不可行；诊断证据保存在对应JSON。
- 运动学检查不代表接触、无滑步或物理跟踪验收。两轮Mimic试跑也不代表ASE训练完成。

## 下一步

复核源到目标的坐标与静止姿态映射；分层检查全身接触与滑步，再分别进行Mimic跟踪评估和ASE小规模训练。优先补齐滑铲、高传等覆盖缺口，不追求旧保真门槛100%通过。

重新生成统计：`uv run --locked python tools/report_motion_coverage.py`。
