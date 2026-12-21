# KV Shadow 独立分层缓存 v1

2026-12-22，实验范围为 Linux 单机、单租户、单写者。KV Shadow 自己写入和恢复 KV Tensor，独立于 DeepSeek 原生 spill 文件。生产采集器仍只读。

## 数据路径

- [Tier](../kvshadow/tier.py) 用进程内 LRU 保存热数据，NVMe 写穿、按文件修改时间淘汰。专用目录要求属主匹配且仅本人可访问，文件锁限制单写者。容量按需增长，不预分配。写入使用临时文件、fsync 和原子替换，保留至少 8 GiB 可用磁盘空间。回读使用 O_DIRECT，校验长度和 SHA256。热缓存上限只含有效载荷，序列化、回读临时缓冲区、模型和页缓存另计。磁盘配额仅针对 .kv 文件逻辑字节。单对象须放得进内存。
- [ShadowConnector](../kvshadow/connector.py) 通过 vLLM V1 外部模块加载。调度器检查完整文件，工作进程按实际块 ID 收集所有层，使用 safetensors 打包；回读按目标块 ID 写回。仅测试单机 TP1、单 KV 组、块维在首位、FullAttentionSpec、同步调度、eager、max_num_seqs=1。只保存首批覆盖完整固定前缀的请求，剩余部分照常计算。不接管本地已命中、LoRA、多模态或无 salt 的请求。调度后文件丢失或损坏会中止该次实验以避免使用无效 KV。当前版本同步写入，未验证写入对尾延迟的影响。
- Agent 使用同一主机受信执行器，工具开始时发送 Unix 数据报。工作进程独立线程将冷数据拉入 RAM。仍需要在请求开始后反序列化并按块复制。若请求到达时读盘尚未完成，可能等待锁。超时前完成和后续消耗分别记录。提示不会修改提示词或向生产端口发起请求。

```python
from kvshadow.tier import hint, prefix

# 确保 domain、revision、cache_salt 和输入来自已授权的会话。
key = prefix(domain, revision, cache_salt, prompt_ids[:512])
queued = hint(private_root, key, wait_ms=500)
```

queued 只代表已发送。调用方应捕获 OSError 并继续工具执行。生产接入前必须使用不可由外部用户伪造的隔离域和 salt，版本摘要覆盖模型权重、模板、分词器、位置编码、量化和 KV 布局。每个实例用独立的私有目录。明文缓存只用于可删除的合成数据。未提供跨租户授权、加密、分布式一致性、TP8、MLA 或在线 Agent 工具自动挂钩。

## 两台实机结果

两台 /data 均位于 NVMe。ModelScope Qwen3-0.6B，BF16，Transformers 5.19.0，CPU 两线程，隐藏 GPU。每次使用 512 个合成前缀 Token 和 4 个新增 Token，真实模型产生 KV，等待 500 / 1500 ms 各六对，交替次序，预热一轮。所有组均以完整重算首 Token 为对照。时间从模拟工具返回到本地首 Token，包含同步恢复和反序列化。排除造缓存、写入、工具等待和网络。按需和提前组都主动逐出内存并实际读盘。每个节点每轮只保留独立临时数据，测试完成后清理。

|节点|完整重算 ms|内存 ms|按需 NVMe ms|提前预取 ms|配对差中位 ms|胜场|
|---|---:|---:|---:|---:|---:|---:|
|107|1006.79|79.15|145.82|84.35|60.18|12/12|
|109|1038.87|95.57|162.92|100.39|64.22|12/12|

[24 对原始时间](tier-pairs.csv)。各列使用中位数，配对差按逐对相减后取中位。107 按需与提前的前向计算中位为 76.93 / 76.81 ms，109 为 90.96 / 91.78 ms。KV 复用减少历史重算，提前预取主要隐藏回读与校验时间。没有生产 TTFT、净成本或 GPU 加速结论。

每台 RAM / NVMe 上限分别 64 / 192 MiB。最后一次采样 RAM 有效载荷 58,724,656 字节，NVMe 文件合计 176,185,344 字节。含预热共 13 次按需回读、13 次提前完成并命中、12 次自动 RAM 淘汰和 10 次 NVMe 淘汰。每台累计写 763,469,824 字节、直接读 1,526,939,648 字节。这里统计应用提交的文件字节，不代表 SSD 物理写放大。

## 复现和 GPU 验收

安装环境使用两机已有 vLLM 81483a299、torch 2.13、Transformers、safetensors。工作目录包含本地 qwen/config.json 和 qwen/model.safetensors，参考 [P0 记录](field-p0.md)。在 Linux NVMe 文件系统的私有目录运行。

```bash
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2
python -m bench.tier_ab
python -m bench.connector_check
python -m bench.model_bridge
```

后两项在两台均通过。第一项对接分层存储做计时。第二项检查 V1 回调、非连续块和不同 salt。第三项使用真实 vLLM 工厂加载连接器，通过模拟调度上下文对 28 层真实 KV 反序映射，按需、预取和内存恢复后的首 Token 均通过。模型前向由 Transformers 执行，未启动完整 GPU vLLM 引擎。

[私有 GPU 试验](../bench/tier_gpu.py) 在本地独立引擎中先用第二条前缀驱逐热数据，再分别触发按需回读和工具期提前回读。只重置该私有引擎的前缀，结果必须同时满足外部缓存事件时序、首 Token 和结束原因一致。只在资源已授权的独立实验目录使用，设置 KV_RUN_GPU=1、KV_SINGLE=1、KV_TIER=1，PYTHONPATH 指向项目根目录，运行 bench/index/watch.py。只检查 GPU 0/1，连续 300 秒空闲且无容器预留才派发，单次子进程上限 300 秒。外部守卫不等同于调度器独占。GPU 资源忙时不要强制启动。107 本次等待单元由独立定时器在上海时间 14:53 停止，109 未启动 GPU 单元。两台未切换任何生产配置。
