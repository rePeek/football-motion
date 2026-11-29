# 训练配置

目标：固定版本ProtoMotions的AMP36人体，使用Newton。当前配方均为实验配置，不代表动作已通过物理验收。

- `ase.py`：继承上游ASE MLP，令判别器批量不超过PPO minibatch；提前拒绝不完整或过大的PPO minibatch。
- `smoke.py`：此前Mimic链路试跑配置，不是ASE。
- `smoke_motions.yaml`：五条分层样本，不是正式训练集。原生XYZ hinge动作先经pack_hinge_library打包成.pt。

## 已验证的ASE启动方式

进入根目录Nix开发环境后，在子模块目录执行。此处使用已有临时五动作包；若/tmp已清理，需要重新打包。

```sh
cd third_party/ProtoMotions
uv run --project ../.. --locked python protomotions/train_agent.py \
  --robot-name amp --simulator newton \
  --experiment-path ../../configs/training/ase.py \
  --experiment-name football_ase_test \
  --motion-file /tmp/football-ase-start.pt \
  --num-envs 4 --batch-size 128 --ngpu 1 --headless \
  --training-max-iterations 2
```

已实际验证4环境/128批量，以及8环境/128批量（每轮多个minibatch）各两轮。策略、判别器和MI相关更新完成，checkpoint数值有限。正式训练需要另行选择动作、训练预算和评估标准，不能把两轮试跑当成学会足球动作。

本配方要求`num_envs × num_steps`是`batch_size`的整数倍；当前num_steps=32。判别器批量为min(上游默认值4096, PPO batch_size)。不要单独用CLI把判别器批量改大而不对齐其他批量。Checkpoint由上游保存到子模块results；日志、临时数据包留在/tmp，不创建runs或备份。

## 当前实验基线

从项目根目录启动，会自动打包当前选定的1004条候选，并把运行信息、输入库和日志放到/tmp：

```sh
uv run --locked python tools/train_ase.py --num-envs 64 --batch-size 1024 --iterations 1000
```

六类采样比例：移动55%、控球15%、传球10%、高传2.5%、射门7.5%、接停10%。移动内部autogen占30%，其余占70%；桶内按文件名家族均衡分配，再分配到镜像成员。类别来自当前标签，未通过运动学初筛的动作不纳入。

当前模拟与参考判别器均使用4步历史，适配大量约0.24秒的短片段；不改变原动作时长。每100轮更新last.ckpt，保存在上游results下的独立实验目录。1000轮是首轮实验预算，不是收敛或物理验收标准；HLC和足球交互不在本轮训练范围内。
