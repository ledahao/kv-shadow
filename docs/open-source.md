# 开源实现与架构取舍

2026-12-20。按项目说明、工具接口和实现范围对照，未在本集群测量这些项目的资源开销或速度。

| 需求 | 可复用的开源项目 | 对本项目的决定 |
| --- | --- | --- |
| vLLM 的 KV 存取和跨实例复用 | [LMCache](https://github.com/LMCache/LMCache) 与 [Mooncake Store](https://github.com/kvcache-ai/Mooncake) | 将来有传输需求时，先验证连接器、KV 格式和恢复语义。P0 不搬运 KV。 |
| 前缀缓存容量估算 | [LMCache Cache Simulator](https://github.com/LMCache/LMCache/blob/dev/lmcache/tools/cache_simulator/README.md) 通过块哈希回放 LRU，首个缺失块会截断前缀 | 有完整块事件时使用同类回放。日志里只有公共前缀长度时，不合成块身份。 |
| 工作负载与淘汰策略分析 | [kv-cache-analyzer](https://github.com/bs258q/kv-cache-analyzer) 分析前缀及容量，[PrefixSim](https://github.com/cacheMon/PrefixSim) 可按位置或实测计算成本比较淘汰策略 | 默认只读取长度和计时。保留 Token 计数和时间估算两种结果。有本机实测成本表后再替换线性近似。 |
| 多副本调度 | [llm-d KV Cache](https://github.com/llm-d/llm-d-kv-cache) 的事件写入与查询评分、[Router 指标](https://github.com/llm-d/llm-d-router/blob/main/docs/metrics.md) | 只在多副本有路由选择时引入。现有本地索引用于分片完整性回放，不接管路由。 |
| 指标与压测 | [vLLM 指标](https://docs.vllm.ai/en/latest/design/metrics/)、[LMCache 指标](https://docs.lmcache.ai/production/observability/metrics.html)、[inference-perf](https://github.com/kubernetes-sigs/inference-perf) | 复用原生计数和延迟定义。dsgb10 的 Unix Socket 实验单独核验输出和恢复长度。 |

## 实施选择

四台 GB10 当前是同一模型的四个 Rank。一次恢复需要满足所有 Rank 的内存下限和引擎的状态约束。在这一部署中，外置索引无法让引擎凭空获得快照空间。先用本地启动数据计算限制因素，再验证压缩工作区后冷请求是否变慢、分叉请求是否真正复用。保留四个长槽及原内存余量。

P0 每个推理组只在 Rank 0 读取本机日志。每台独立 RTX 实验机只读本机测试结果。不需要部署额外数据库服务、消息队列、常驻 Web 进程或 GPU 采集进程。历史 LRU 仅在变更输入时手工运行一次。分析器与现有实验调度器分离，移除采样任务不影响推理或实验。

扩容到两个四节点副本后，先按模型、租户、拓扑和副本隔离数据。对 vLLM 可先使用原生指标与 KV 事件。只有当影子数据能说明跨副本存在额外可复用前缀，且加载、传输、排队的总开销低于重新 Prefill，才值得启用跨节点缓存。不能把 dsgb10 工作区公式用于 vLLM，也不能用 RTX 索引算子计时代替 GB10 整机结果。
