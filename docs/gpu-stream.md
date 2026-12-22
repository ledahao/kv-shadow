# 107、109 独立 GPU 流式对照 v2

2026-12-22 上海时间 02:59，两台用户级 kv-stream2.service 均处于 blocked_by_workload。两台各八卡采样利用率均为 100%。已验证 AsyncLLM、指标读取模块和连接器可在禁用 CUDA 时导入，尚无真实 GPU 样本。107 上此前的 kv-tier-gpu 等待单元已停用。此前 CPU 数据见 [独立缓存实验](tier.md)，不可填入本轮结果。

## 运行限制

工作目录 /data/aaron/kv-stream2，模型为已校验的本地 Qwen3-0.6B。每台一个独立用户服务，禁用等待进程 CUDA。守卫每 30 秒检查一次，限 11 小时，systemd 硬上限 12 小时，进程组统一清理。等待任务为临时单元，重启后失效。检查到 Docker GPU 预留、其他计算进程、内存不足或查询失败时不派发。只允许 GPU 0/1，候选卡利用率为 0、显存占用低于 512 MiB、空闲超过 16 GiB，主机可用内存至少 24 GiB，连续 600 秒后再取得同用户实验锁并复查。运行期每秒检查外部进程及容器，发现竞争或超过 300 秒终止实验。此守卫没有资源调度器独占保证。无线上模型调用、无监听端口、不修改生产前缀缓存。

在有权限的独立工作目录准备项目模块及 qwen 模型目录。用安装 vLLM 的 Python 运行，工作目录应为私有目录并加入 PYTHONPATH。入口为 KV_STANDBY=1、CUDA_VISIBLE_DEVICES 为空的 python -B -m bench.stream_guard。现场 systemd 设置 Nice=17、CPUQuota=250%、MemoryMax=12G、IOSchedulingClass=idle、RuntimeMaxSec=12h、TimeoutStopSec=8 和 KillMode=control-group。手工停止只需 systemctl --user stop kv-stream2。不可直接调用推理脚本绕过守卫。

## 实验与判定

使用 vLLM 81483a299 的私有 AsyncLLM、单 GPU、BF16、eager、单并发。每台预热一组后做 12 组三臂对照。模拟工具等待 500 和 1500 ms 各 6 组，六种执行顺序各两次。每轮前 512 个合成 Token 相同，尾部 4 个变化，生成 4 Token。冷组无 cache_salt，连接器不会保存这两轮。其余两组通过额外请求制造内存淘汰，私有 GPU 前缀在每次提交前重置。按需组须看到写入和提交后回读。提前组须在提交前完成真实回读，提交后确认使用。模型输出、结束原因、前缀复用量和直方图计数均须通过，首包合并多 Token 或数据不全不报告收益。

- ttft_ms 为第二轮调用到本地流式客户端收到首个 Token 的时间，不含外部网络。
- prefill_ms 为私有引擎 vllm:request_prefill_time_seconds 直方图差值，口径为调度到首 Token，含同步恢复。并非 CUDA 内核独占时间。
- two_turn_prefill_ms 累加两轮引擎 Prefill。two_turn_active_ms 累加两次提交至完整输出，覆盖首轮同步写入对请求的影响。排除工具等待、额外压力请求、预热和外部异步 I/O 成本。
- 等费率串行时间节省率为 100 × (1 − 实验组总时长 / 对照组总时长)。分别输出冷组到按需、按需到提前、冷组到提前。保留负值、胜场和配对中位差。时间口径不能直接推断整组账单、净收益或生产 TP8 延迟。

## 查看状态

在各自工作目录读取 gate.json，或使用 journalctl --user -u kv-stream2。完整通过后才原子发布 stream-results.json，其中 rows 是逐组数据，summary 为分对照汇总。failed、interrupted、expired、blocked 均不代表已有结果。结果仅保留在相应节点，不自动切流或推送。

后续实验已改用 [V2 分块协议与队列](v2.md)，上文为上一轮历史记录。
