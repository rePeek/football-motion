# 训练配置

目标：固定版本ProtoMotions的AMP36人体，使用Newton。当前配方均为实验配置，不代表动作已通过物理验收。

- `llc.yaml`：ASE LLC唯一参数来源：并行环境、PPO batch、轮数、rollout、history、checkpoint间隔、数据采样权重。
- `ase.py`：继承上游ASE MLP，读取`llc.yaml`并应用；判别器批量不超过PPO minibatch，提前拒绝不兼容的批量与rollout。
- `smoke.py`：此前Mimic链路试跑配置，不是ASE。
- `smoke_motions.yaml`：五条分层样本，不是正式训练集。

## 推荐启动方式

从项目根目录执行。训练规模写在llc.yaml，命令行只做临时覆盖：

```sh
uv run --locked python tools/train_ase.py
uv run --locked python tools/train_ase.py --iterations 50        # 短试跑
uv run --locked python tools/train_ase.py --config /tmp/other.yaml # 其它参数集
```

当前llc.yaml为1024环境、batch 4096、1000轮、32步rollout、4步history、每1000轮保存；这组保持判别器与PPO更新比例，已实测约2.04万samples/s。要换成吞吐优先的8192 batch，只需修改llc.yaml的`run.batch_size`。

脚本会校验`num_envs × num_steps`能被batch_size整除，并校验llc.yaml的num_steps与上游配方一致，避免命令行与配置各写一套。

数据采样权重也在同一文件中；六类比例为移动55%、控球15%、传球10%、高传2.5%、射门7.5%、接停10%，移动内部autogen占30%。类别来自当前标签，未通过运动学初筛的动作不纳入。

每次运行会重新打包当前选定的1004条候选，输入库写到/tmp，训练日志和运行记录写到项目根目录的`log/<实验名>/training.log`和`log/<实验名>/run.json`，checkpoint写到上游results下的独立实验目录。run.json记录生效参数、数据分组和checkpoint路径；log/不纳入Git。1000轮是实验预算，不是收敛或物理验收标准。

实时查看日志：

```sh
tail -f log/<实验名>/training.log
```

## 直接调用上游入口

确需绕过train_ase.py时，先导出`FOOTBALL_TRAINING_CONFIG`，否则配方回退到内置默认值（history_steps=4、checkpoint_every=100）：

```sh
export FOOTBALL_TRAINING_CONFIG=$PWD/configs/training/llc.yaml
cd third_party/ProtoMotions
uv run --project ../.. --locked python protomotions/train_agent.py \
  --robot-name amp --simulator newton \
  --experiment-path ../../configs/training/ase.py \
  --experiment-name football_ase_test \
  --motion-file /tmp/football-ase-start.pt \
  --num-envs 1024 --batch-size 4096 --ngpu 1 --headless \
  --training-max-iterations 1000
```

这种方式仍需手动保证命令行规模与llc.yaml一致；推荐用train_ase.py，避免两套参数不一致。

## 4060 Ti 16GB吞吐测试

同一1004动作库、seed=0、32步rollout、4步history、64维latent及默认学习率；每组100轮，排除前20轮。Samples/s按每轮样本数除以后80轮平均总耗时计算，不含打包和启动。显存为每秒采样的整卡峰值（可能漏掉瞬时尖峰）；测试时关闭预览窗口。

| Envs | PPO batch | Samples/s | 显存峰值 GiB | 跳过更新的PPO batch比例 |
|---:|---:|---:|---:|---:|
| 256 | 4096 | 10414 | 4.0 | 0 |
| 512 | 4096 | 15171 | 4.4 | 0.75/256 |
| 1024 | 4096 | 20395 | 5.6 | 0 |
| 1024 | 8192 | 25636 | 5.6 | 0 |
| 2048 | 4096 | 23920 | 7.5 | 0.9375 |
| 4096 | 4096 | 25733 | 12.2 | 0.75 |

所有组均无OOM或异常梯度，checkpoint完整保存。结论不能只看Samples/s：2048和4096组在PPO裁剪保护触发后跳过大量actor更新，4096比2048只快约7.6%却多占近5GiB显存，因此两者不能当作同级对照。

当前推荐：**1024环境/8192 PPO batch**，25636 samples/s，显存峰值5.6GiB，是已测组合中吞吐最高且最省显存的点；其代价是每个rollout的判别器更新次数比1024/4096少。若希望保持判别器与PPO更新比例不变，用**1024/4096**。继续加到5120或6144预计超过为瞬时尖峰预留的14.5GiB预算，本轮未测。

PPO batch 4096与8192不是同一算法预算：8192把每轮PPO更新减少一半。需要保持原更新比例时，应同时放宽batch并观察收敛，不能只拿吞吐做结论。

这里只选吞吐参数，不证明收敛或稳定行走。当前倒地问题仍需单独排查，不宜直接按吞吐最优配置盲目长训。
