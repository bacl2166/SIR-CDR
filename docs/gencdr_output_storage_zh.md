# GenCDR 独立输出磁盘

24 GiB 是磁盘工程余量，未被测量为模型运行的理论最低值。它用于给并发检查点、优化器状态和原子写入临时文件留空间。默认保留此门槛，但现在检查的是**实际输出目录所在文件系统**，不再因只读输入盘空间偏低而阻止写入另一个空闲磁盘。

使用方式：

```bash
python experiments/run_gencdr_baseline.py \
  --root /Data/lihb/SIR-CDR \
  --output-root "$HOME/SIR-CDR-runs/gencdr_baseline" \
  --source-batch amazon-expansion-dual-ndcg-disk24-v1 \
  --batch-id gencdr-reconstruction-amazon-home-v2 \
  --max-workers 8 --poll-seconds 60
```

- 所有既有输入、数据划分、商品嵌入、SIR结果仍在 /Data，读取和哈希核验方式不变。
- 新 request、锁、模型、日志、验证、测试、汇总写到 `$HOME/SIR-CDR-runs/gencdr_baseline/gencdr-reconstruction-amazon-home-v2`。
- 原基线批次尚未训练的声明也保留；新批次使用独立命名空间，不覆盖旧源代码身份。
- 模型结构、训练参数、随机种子、SIR完成门槛和学术复现边界不变。这仍是已披露的 GenCDR 重构对照实现。
- 未指定 --output-root 时，目录布局维持旧默认。

若旧控制器仍在等待 /Data 空间，切换前执行：

```bash
CUDA_VISIBLE_DEVICES="" /Data/lihb/envs/sir-cdr/bin/python \
  experiments/retire_idle_gencdr.py --root /Data/lihb/SIR-CDR \
  --original-tool /Data/lihb/SIR-CDR-amazon-eight
```

该工具只接受旧 c4a8af5 清洁版本与旧 request 的源码哈希一致，使用 pidfd停止旧控制器的新派发，再核验无worker、jobs/status/logs下无任何任务或准入尝试文件并等待过渡子进程稳定，才退出旧等待器。发现训练已开始或已有尝试记录会拒绝并恢复旧控制器，不发送worker信号，不删除已有产物。真实Linux信号行为由原八卡交接函数提供，本地Windows不执行真实进程退休。

新批次查询必须带相同输出目录：

```bash
CUDA_VISIBLE_DEVICES="" /Data/lihb/envs/sir-cdr/bin/python \
  experiments/run_gencdr_baseline.py --root /Data/lihb/SIR-CDR \
  --output-root "$HOME/SIR-CDR-runs/gencdr_baseline" \
  --batch-id gencdr-reconstruction-amazon-home-v2 --action status
```

不要用旧默认 /Data 批次的状态判断新批次是否运行。主目录剩余空间也需要持续观察；24GiB门槛不是完整12组峰值占用保证。
