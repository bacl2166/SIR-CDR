# GenCDR 四卡续跑

适用批次：`gencdr-reconstruction-amazon-home-v2`。仅在原控制器、工作进程
均已停止后运行。本工具不会终止任何进程。

原代码目录保持 `8a97702bd0d3ce96fabde255216275e7c519f65c`：
`/Data/lihb/SIR-CDR-gencdr-storage`。新的入口在独立 checkout 中执行，
加载原模型、数据读取、断点恢复、验证冻结与测试代码。

默认固定 GPU 0、1、2、3，并发不超过 4；启动时把这些索引解析为物理 UUID，
写入不可变资源收据。不会自动改用其他四张卡。只在指定卡没有计算进程、
利用率不超过 5%、空闲显存至少 24 GiB 时自动启动，否则等待。
每个方向固定一张卡，三个种子排队运行，已完成任务按原哈希校验后跳过。

原请求中的八卡上限、模型身份、数据划分、参数、原 `runtime.json` 均保留。
四卡有效上限、每个任务的新 UUID、初始检查点哈希另存于
`resource_continuations/four-gpu-v1/receipt.json`。更换卡只允许 GPU 型号、
torch、CUDA、配置完全相同，实际运行环境另存于每个任务的同名 sidecar。
这属于记录清楚的资源策略修订，不声称不同物理 GPU 间的位级一致性。
恢复位置为最后成功保存的完整轮次；中止时尚未保存的进度需要重算。

输入根目录：`/Data/lihb/SIR-CDR`，不重新下载、不划分数据、不覆盖 SIR 语义 ID。
输出继续使用 `/home/lihb/SIR-CDR-runs/gencdr_baseline/` 下原批次目录。
原 24 GiB 输出盘门槛、主机内存与压力检查照常执行。

预检（只读，不启动工作进程）：

```bash
cd /Data/lihb/SIR-CDR-gencdr-four
HF_HOME=/Data/lihb/hf_cache HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES="" \
  /Data/lihb/envs/sir-cdr/bin/python experiments/resume_gencdr_four_gpu.py \
  --action inspect --gpu-indices 0 1 2 3
```

运行入口：

```bash
HF_HOME=/Data/lihb/hf_cache HF_HUB_OFFLINE=1 \
  /Data/lihb/envs/sir-cdr/bin/python -u experiments/resume_gencdr_four_gpu.py \
  --action run --gpu-indices 0 1 2 3 --poll-seconds 60
```

所有 12 个训练任务完成后，原管线自动冻结验证选择，再完成 12 个测试任务、
三种子均值与样本标准差汇总。模型仍标注为
`GenCDR-reconstruction-common-assets`，不能写成作者原代码的完全复现。
更换执行卡的事实应随实验环境披露。检查点、选择依据和最终测试指标不得拼接。
