# P0 现场核验和独立实验

2026-12-22 上海时间。生产只读，实验使用独立数据。KV Shadow 自身未另划生产 CPU 或 SSD 数据池。

## Spark DeepSeek

四个 Rank 启动日志均分配 12 GiB 会话池，跨请求上限每 Rank 11.25 GiB。引擎 state_reserve 调用 cudaMalloc，属于 GB10 统一内存，不能再加算一份 CPU 缓存。Rank 0 最新日志 store 为 7597.4 MiB，其他 Rank 无同口径实时用量。保留四个 1M 与十二个 128K 槽。当前启动没有零池，尚无候选解决低内存启动的配对证明。

103–106 每台原生服务进程均打开各自的 .service.spill。findmnt 指向 NVMe，stat 的文件长度与已分配块确认每台预分配 32 GiB，共 128 GiB。Rank 0 上次写出时逻辑占用 9.21 GiB，历史峰值 9.86 GiB。不能把上次写出读数乘四当作实时有效数据。引擎记录 926 次写出、195 次恢复，累计 41286.2 / 8850 MiB，属于服务层口径。

生产 Warm=0、Matched=0。189 次推断续算，6 次首轮取消。生产未部署实验预取补丁。无工具开始、预取完成、请求提交、首 Token 四个时间点的可信关联，不对外报告收益。Nexus v2 观测 2732 请求、82.04% Token 命中率、236.2 ms Prefill 中位数，计量窗口 1.631 整组小时/百万有效 Token。成本单价、配对节省和客户端首字延迟为空。独立实验不能写入生产收益字段。

## vLLM 采集

在本机每 120 秒执行一次 `python3 -B -m kvshadow.live PORT`。控制目录为私有目录。只向回环地址 GET /metrics，最大 4 MiB，单模型。每端口保存最近 30 个区间，不发送业务请求。计数回退、模型变化、长间隔或不可用均断开窗口。只对完成计数吻合、无异常结束且生成量充足的生成服务输出整组时间代理量。汇总无法验证每请求非空、去重或租户，不能直接计费。传入 `--group-hour NUMBER --currency CNY` 可按实际整组时价折算。新增文件仅在节点本地，未改变 Nexus 接口。systemd-run 临时任务重启后需重新布置。

- 107 当前容器 cde8b75cb、109 独立环境 81483a299 的真实 vLLM 类通过整数与字节哈希、聚合、缺片和清空合成测试。107 采样 device 10156416 Token，host 和 disk 均为 0。63.27 秒区间 11 次完成，输入 684、输出 150，平均引擎 TTFT 37.15 ms、Prefill 22.99 ms，21.07 整组小时/百万有效 Token。区间很短，查询与完成跨窗口，不能据此和 Spark 排名。
- Spark 104–106 三个环境 7cb5dae22 核验事件类型定义。Embedding、Reranker、ASR、Router 四端点均可读取前缀及来源计数，host 和 disk 为 0，kv_offloading_size=None。未挂接线上事件流。103 的 DeepSeek 走独立引擎。
- 109 生产 TP8 容器反复启动，Worker 记录 CUDA device busy or unavailable。禁止将重启窗口当作空闲。探针当前记录 unavailable，不猜测费率或收益。

## 独立队列

RTX 使用 bench/index/watch.py 和同目录 reservation.py，显式设置 KV_RUN_GPU=1。容器设备申请、NVIDIA 运行时、设备挂载、检查异常均阻止派发，仍检查 GPU 0/1 的进程、利用率和显存，连续 300 秒后才竞争同用户共享锁。无调度器独占保证。109 两个用户单元 kv-p0-index 与 kv-p0-vllm 已核验阻塞状态。单卡任务另设 KV_SINGLE=1，在含本地 qwen 权重和 bench/vllm_single.py 的独立目录从 vLLM Python 环境启动。只清空私有实例的前缀。4096 输入、生成 1 Token、12 对交替顺序，比较冷启动前缀与已驻留前缀。计时排除预热和造缓存，不能证明 NVMe 或生产净收益。Spark 的 agent-v1 四机队列和 600 秒限制不变。

## 109 CPU 与 NVMe

使用 ModelScope Qwen/Qwen3-0.6B 的 config.json 和 model.safetensors，按官方仓库 SHA256 校验。Linux ext4 NVMe 独立目录下执行 `CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 python -B bench/agent_cpu.py`，Transformers 5.19.0，BF16，两个 CPU 线程，内存限制 5 GiB。每轮从 512 个合成 Token 产生实际的 56 MiB KV，fsync 后两组均经 O_DIRECT 完整回读，追加相同 4 Token，首 Token 与 516 Token 完整重算比对。预热一组，随后每档 6 对，交替先后，工具等待为模拟。每次仅保留一个临时文件，结束清除，模型文件保留。首 Token 计时从模拟工具返回到本地 argmax，排除等待和历史 KV 构建。提前组同样消耗 I/O 和 CPU，隐藏延迟不等于节省计算成本。

首轮 v1 的 500 / 1500 ms 两档分别 6/6 胜，按需与提前的中位时间分别 98.96→76.73 ms、100.72→77.14 ms。逐对差中位 21.51 / 21.69 ms。前向中位 74.20→76.73、74.58→77.14 ms，无计算加速证据。v2 增加完整重算计时，输出 cpu-v2.json，需使用独立目录复测。

02:16 后从 107 到 109 两条内网路径均超时。v2 启动后未能复核完成状态，109 用户任务若经历主机重启需要重新核验。107 上 kv-p0-readback 最多运行 12 小时，每 5 分钟以已知主机密钥尝试读取一次隔离结果。命令为 `python3 -B -m tools.collect_cpu USER@HOST /absolute/experiment/directory`。校验成功后仅写出 cpu-observed.json 汇总并停止，不启动推理。
