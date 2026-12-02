# Food→Kitchen SIR-CDR 后续调参

目标是改善 NDCG@5、NDCG@10 并兼顾 HR@5、HR@10，不保证超过基线。
原 SIR-CDR 数据、语义 ID、模型主干和原评分配置保持不变。仅调训练超参数，
不增加候选池、不另做融合选参、不修改评估定义，不拼接不同轮次或种子的最大值。

## 固定预算

| 组别 | 相对原配置的变化 |
|---|---|
| c00 | 原配置，直接复用42/43/44三个原模型，不重新训练 |
| c01 | learning_rate=0.00005 |
| c02 | learning_rate=0.0002 |
| c03 | retrieval_temperature=0.05 |
| c04 | retrieval_temperature=0.2 |
| c05 | generation_loss_weight=0.5 |
| c06 | cpf_weight=0.03 |
| c07 | 同时采用c01、c03、c05、c06的变化 |

原默认值由固定源码与原运行配置校验：学习率0.0001、温度0.1、生成损失权重1、
CPF权重0.1。批次8、梯度累积2、最大30轮、早停5、原hybrid评分/500候选/
生成分数权重0.5均保持原值。损失权重和推理分数权重是不同参数。

阶段一：7组新配置各以seed42训练。按相对c00四项验证指标均不下降优先，
再按双NDCG均值、双HR均值、NDCG10、固定组号顺序，选择2组新配置。
即使没有候选达成四项不下降，也按预定次序确认两组，避免临时增加预算。
阶段二：两组分别增加seed43/44，最多新增11次训练。阶段三：用三种子验证均值
作相同规则选择，与原三种子控制组比较。如果没有合格改进，保留c00。
训练内部延用原双NDCG均值早停与保存策略，同分保留较早轮次。

阶段四：保存不可变验证冻结记录后，仅测试选中配置的三个模型；汇总测试均值和
样本标准差，与同数据资产GenCDR重建的三个对应种子比较。最终报告明确记录
`all_four_means_higher`，若为false就如实报告，不根据测试结果追加搜索。

## 资源和路径

用户已确认四卡总上限：等待现有GenCDR批次所有12个测试完成、结果/收据绑定
一致且本人基线进程退出后，才能启动任何调参GPU任务。只使用物理GPU0--3，
默认最多并发4组，已被占用的卡自动等待。启动前要求无计算进程、利用率<=5%、
空闲显存>=12GiB，保留原主机压力检查、每任务24GiB内存和输出盘24GiB门槛。
没有进程终止、抢占或自动启用GPU4--7的行为。

- 原模型代码：`/Data/lihb/SIR-CDR-amazon-rec`，固定
  `bdc5616961b4710adfd24c73ce53f86233351d39`。
- 输入根目录：`/Data/lihb/SIR-CDR`。
- 原SIR批次：`amazon-expansion-dual-ndcg-disk24-v1`。
- 等待GenCDR批次：`gencdr-reconstruction-amazon-home-v2`。
- 新输出：`~/SIR-CDR-runs/food_kitchen_hpo/food-kitchen-ndcg-v1/`。
- 新模型各自从种子初始化训练；原c00只读复用。中断的新训练按完整轮次检查点恢复，
  继续使用先前登记的物理GPU UUID。完成记录通过哈希校验后跳过。

原测试报告已经生成，不能把这轮描述为从未接触测试集的首次盲测。所有新配置
选择只依据验证集，但研究属于事后扩展，必须披露先前探索与测试暴露的可能性。
SIR额外获得调参预算而当前GenCDR是固定配置，比较属于“调参后的SIR对固定配置
GenCDR重建”；不能宣称是等预算比较、作者原版完全复现或未经统计检验的显著提升。

## 执行入口

在独立已提交工作区中，运行以下入口即可先等待、再自动执行完整流程：

```bash
export HF_HOME=/Data/lihb/hf_cache HF_HUB_OFFLINE=1
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
/Data/lihb/envs/sir-cdr/bin/python -u experiments/tune_food_kitchen.py \
  --action run --max-workers 4 --poll-seconds 60
```

`--action status` 是只读状态入口，报告控制组复用数、筛选7组、确认4组、
冻结状态及三个测试报告的完成数量。`WAIT_GENCDR`表示正常等待基线；
`FOOD_KITCHEN_HPO_COMPLETE`才表示新研究完成。任何配置或源码身份变化会拒绝
静默复用旧记录；工作进程失败后停止新分派并等待其他任务结束，保留失败日志。
