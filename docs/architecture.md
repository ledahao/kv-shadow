# 影子分析与元数据协议

## 默认部署

每个推理组只在 Rank 0 执行 [P0 定时任务](p0.md)。启动数据与请求完成行共享一次增量读取。容量和成本分析不需要本地索引。RTX 报告只读取已有试验文件。历史模拟和实时索引分开部署，详见[开源调研](open-source.md)。

## 两条独立数据路径

```mermaid
flowchart LR
    L[Rank 0 日志] --> A[增量解析]
    A --> D[(SQLite 计数与游标)]
    D --> R[复用统计和候选快照位置]
    D --> M[四层评价和整组计量]
    B[隔离 A/B 对照结果] --> M
    M --> F[本地聚合快照 nexus.json]
    L --> P[工作区容量回放]
    W[源代码计算表] --> P
    E[vLLM 每个 Rank 的事件] --> V[事件转换器]
    V --> U[Unix Socket]
    U --> I[(分片索引)]
    I --> Q[候选公共前缀长度]
```

日志侧可以独立运行。vLLM 接入侧提供事件转换器与本地 Unix Socket 服务，业务端还需提供可信的事件订阅与转发。两条路径均未向推理引擎提交缓存恢复操作。

## 单独运行 R1 采样

```bash
python3 -m kvshadow.shadow "$RANK_ZERO_LOG" --out run --interval 60
```

省略 `--interval` 时读取一次。使用单独的输出目录运行每个采样实例。程序跟踪文件路径、inode、读取偏移和启动周期，保存最多 512 条待配对请求，SQLite 保留最近约 100,000 条完成记录。每份报告读取当前周期最近 50,000 条，分为全部和输入长度至少 8,192 的两组。相同 inode 在两次读取之间截断并快速长回时可能漏掉轮转。

| 字段 | 含义 |
| --- | --- |
| `reused / tokens` | 按输入 Token 加权的复用率 |
| `1 - cold / requests` | 至少复用一个 Token 的请求比例 |
| `cold_ms / total_ms` | 完全冷启动请求的 Prefill 时间占比 |
| `snapshots_nonzero` | 请求结束时记录了至少一个窗口快照 |
| `kinds` | 复用来源或冷启动原因 |
| `what_if_nonzero_pool` | 假设有完整快照时的候选位置及 Token 上限 |

候选恢复位置取公共前缀与输入长度减 128 的较小值，再向下对齐快照间隔。它没有检查每个分片、快照淘汰、源会话保存长度或真实 CED 状态。当前每个预填充命令最多容纳 8 个快照，选择更密的间隔时需要同步限制分块。

## 元数据服务

在仓库根目录启动，第二个终端从相同目录发送合成事件。

```bash
python3 -m kvshadow.catalog
```

```bash
python3 -m kvshadow.replay
```

每个 Unix Socket 连接接收一行 JSON，返回 `shadow_tokens`。接口面向受信本机调用者。存储路径为 `run/catalog.db` 和 `run/metadata.sock`。索引限制 50,000 条分片记录，查询只计入过去一小时内写入的记录。服务异常退出后，先确认没有其他实例使用该套接字，再移除遗留套接字。

- `store` 以父哈希和有序块哈希登记链。`drop` 删除指定分片，`clear` 清空该命名空间内的一个 Rank。
- `lookup` 从给定父块起逐块匹配，遇到父链不符、过期或缺失任一 Rank 即停止。对多个 KV 组逐组检查，业务方须取全部必要组共同支持的长度。
- 命名空间包括引擎版本、租户、模型摘要、Tokenizer 和模板版本、并行布局、数据类型、适配器、副本、启动代次、KV 组、块大小及分片数。由可信调用方构造这些字段。连接重建或丢失事件后应更换代次。
- 事件转换器区分整数与字节哈希，不转发 Token ID。不要把一条已经聚合的事件复制成多路独立分片证明。元数据命中后仍须由引擎验证数据有效性和恢复位置。

## vLLM 环境

在安装了相应 vLLM、PyTorch 和 msgspec 的独立环境中运行以下命令。验证程序使用该环境的 KVEventBatch、KVEventAggregator 和 KVConnector V1 基类，使用合成块事件，禁用 GPU。

```bash
CUDA_VISIBLE_DEVICES="" python3 -m kvshadow.verify_vllm
```

扩展到多个副本时，每个副本使用不同的 `replica`。四 Rank 约束来自当前 dsgb10 引擎。可将八台 GB10 分成两个独立的四节点副本。实际跨副本路由、负载均衡和 KV 传输需要另行实现。
