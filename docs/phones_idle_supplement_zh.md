# Phones→Electronics 空闲卡补跑

原代码保持 a887bd389ff72eb14ec96be0dfb876a61dae9331，数据根目录保持
`/Data/lihb/SIR-CDR`，原批次保持 `paper-reference-v2`。不划分数据、不生成
新语义 ID、不更改参数或源模型代码，反方向已经完成的三组训练不重跑。

2026-12-09远程核实：Phones→Electronics seed42训练完成但验证未复核；seed43/44
没有训练记录或检查点。任务为seed42验证、seed43/44训练及验证。
阶段是否完成根据原模型身份、运行配置、检查点、验证缓存和复核绑定校验，
不能只根据一个文件存在认定完成。

新入口 `experiments/resume_phones_electronics.py` 从独立控制工作区执行，
先导入固定原代码，再调用原调度器和原训练/验证入口。仅自动使用GPU4--7中
没有计算进程、利用率<=5%、空闲显存至少12GiB且满足原smoke实测要求的卡。
每任务主机内存预留24GiB；原输出盘可用空间少于24GiB则等待。无空闲卡则轮询。
已存在的GPU UUID绑定不覆盖；不能在其他卡恢复旧任务而不记录迁移。
现有seed42绑定GPU4，新seed43/44自动分配其他可用卡。没有进程终止或抢占操作。

原批次的实验声明、旧检查点与正式测试冻结机制保持不变。补跑只完成训练和
验证，不绕过其他方向未完成造成的整批测试冻结门槛，也不宣称正式推荐测试完成。
`PHONES_TRAIN_VALIDATION_COMPLETE`表示本方向三种子训练与验证均完成。

原始输出：`artifacts/llm_cdr_v1/gencdr-shared-loo-v1/paper-reference-v2/phones_to_electronics/seed*/`。
任务日志：`/Data/lihb/SIR-CDR/logs/phones-supplement-seed*.log`。
协调器运行和资源审计另存在原批次控制目录的`phones_idle_supplement`子目录。
代码或原运行身份不一致时停止排查，不覆盖已有完成结果。

2026-12-09权限兼容修复：同用户的部分进程允许读取命令行，但禁止读取
`/proc/<pid>/cwd`。进程清单现在仅记录工作目录链接路径，先按相关脚本与任务
过滤。无关进程不读取cwd；相关进程提供绝对根目录时直接检查，只有相对根目录
才读取cwd。相关进程的根目录无法确认时仍停止，避免绕过重复任务保护。
该修复通过9项定向测试及409项完整回归（2项现有检查在Windows跳过），
并经独立审查；实际服务器运行需部署后再次核对日志。
