# KV Shadow 1.1 控制面与收益验收

## 架构和所有权

KV 由推理引擎管理。KV Shadow 只保存位置、时效、资源状态与反馈。它不读写 vLLM 原生块文件，不替换调度器，也不建立跨节点 Tensor 通道。优先在兼容副本之间移动请求。单个 TP8 或四 Rank 副本只能整体参与路由。

```text
可信 Agent / 引擎适配器 ──原生哈希、等待时间、状态──> control
       │                                             ├─ 建议 ──> Nexus
       │                                             └─ 可选本机提示
       ▼                                                     ▼
vLLM GPU 前缀缓存 ── OffloadingConnector ── CPU 主层 ── 原生 fs / NVMe
       │
       └─ 请求结果与计费窗口 ──> sample / benefit

GB10    原引擎活跃 KV 与原生 NVMe ──只读日志或指标──> sample
```

| 模式 | 读写者 | KV Shadow 的资源和边界 |
|---|---|---|
| 默认 observe | 当前引擎 | 仅按需运行。监控定时器和控制进程均需显式启用 |
| GB10 / 未识别的 ARM64 | 已有引擎的 NVMe 层 | 新增 CPU KV 0，新增缓存文件 0，拒绝额外 writer、GDS 及 RAM 预热。没有原生落盘证据时只观测 |
| 独显 cpu | CPUOffloadingSpec | 用户指定整组 CPU 预算，GPU 是否保留块由 vLLM 决定 |
| 独显 fs | TieringOffloadingSpec 和内置 fs | CPU 主层加本地文件系统，读线程 2、写线程 1。可单独启用 Agent 提示 |
| 已验证的独显 gds | FSOffloadingSpec 和 cuFile | 无 vLLM CPU KV 主层。索引 8192、I/O 线程上限 2。索引淘汰不释放磁盘文件 |
| 兼容 arena | 旧版专用插件 | 固定容量及独占写锁，仅用于原有适配镜像，和新模式分别安装 |

配置步骤见[安装手册](install.md)。请核对[原生后端指南](https://docs.vllm.ai/en/stable/features/kv_offloading_usage/)和目标镜像实际接口。安装仅生成配置，不会启动 vLLM。只读采集不需要更换现有连接器。原生 fs 的磁盘硬限额由项目配额或专用卷执行，KV Shadow 不会遍历或删除引擎文件。低空间会抑制读盘建议，无法叫停已启用的引擎写入。使用独立目录和 I/O 限制，避免和权重加载、RAG 争用。GB10 不改变现有 Session Pool、四个长槽和工作区。元数据和引擎原生 I/O 仍消耗内存。

## 先做离线回放

从源码根目录或解压后的 1.1.0 包运行。示例只生成合成事件，未启用网络或预取。可把最后一段命令替换成已安装目录下的 kv-shadow。

```sh
python3 -B examples/demo.py | ./kv-shadow control examples/control.json.in
python3 -B examples/demo.py benefit | ./kv-shadow benefit
```

第一条包含两个副本的健康事件、八个分片和一次最终预测。预期 west 可用 480 / 512 Token，选择 demand。第二条故意让同样的缓存命中率产生不同的延迟和费用，预测外的合成对照输出 25 ms TTFT 差、25% 同步非解码时间差和 10% 整组成本差。字段 source=synthetic、prefetch_attributable=false。**这些数字只用于检查计算公式。**

## 原生事件接入

每个控制进程服务一个可信的模型兼容域。进程从标准输入读取 JSONL，每行最多 1 MiB，输出一行结果。建议由已有节点代理保持管道，不能逐请求重启。只接入已认证的引擎或内部 Agent，禁止透传客户端字段。也可在可信 Python 进程单线程调用 `Control(config).handle(event)`，退出时调用 `close()`。标准库即可。配套接口在 `kvshadow/vllm_events.py`，不包含自动订阅生产事件总线的服务。

1. 使用 vLLM 自己的分词、模板、cache_salt、哈希算法与一致的种子。控制端不从字符串推断 Token。只允许同模型权重、分词器、模板、KV 精度、哈希规则和实际可见域的副本进同一配置。不同并行组按 source 分开。配置 generation 是兼容域摘要，sources 各自的 generation 取安装 status 的存储代际。观察既有后端时由受信代理按等效清单生成。存储代际不同的事件须带 storage_generation。每次引擎重启更换 epoch，重建控制进程。
2. 目标 vLLM 开启 GPU 前缀缓存后，由引擎所有者单独确认事件开关。配置生成器设置 self_describing_kv_events，fs 打开 enable_kv_events。引擎还需在 `--kv-events-config` 设置 enable_kv_cache_events。原始事件可能包含 Token 和盐，须在可信边界内过滤。使用完整的 32 字节哈希，关闭整数截断。新版适配器要求 group 0、单组完整注意力、每块与每个哈希跨度一致。混合、滑窗、多模态、LoRA、额外前瞻 Token 与不兼容身份走原生路径。不要发送旧版 V2 自定义链。
3. 在引擎侧将已校验的绑定和 BlockStored / BlockRemoved / AllBlocksCleared 交给 `native_event(event, binding, block_tokens)`。绑定含 model、generation、storage_generation、epoch、backend、stamp_ms、rank、scope。scope 使用经授权的租户和 cache_salt 可见域摘要。每条事件归属必须可证明。若只有聚合事件，不可复制成八个 rank 冒充八卡证据。分片缺失时缩短命中前缀。流断开、丢序或清空缓存时立即发送 reset，废弃旧索引、健康和未核销提示。新建存储代际时重启控制进程。
4. 引擎请求已填好 block_hashes 后调用 `native_prefix(request, block_tokens, cache_salt=trusted_salt)`，只返回 input_tokens 和完整块哈希。至少保留最后一个 Token 由引擎计算。工具调用期间用已知的上一轮前缀，工具返回后用实际新请求重算。只持有会话标识或无法提前获得可信哈希时跳过。原生事件只证明近期可见，实际加载与失效校验由引擎负责。

## 流协议和资源保护

以 examples/control.json.in 和 examples/demo.py 为可执行字段示例。所有摘要为 64 位小写十六进制。每行除 stats 外均需 model、generation。时间戳 stamp_ms 为 UTC 毫秒，健康与预测有效期小于 2 秒。配置绑定最多 32 个副本、每副本 1、4 或 8 个分片。控制进程只存内存索引，最多 32768 行、90 秒有效期、4 条近期前缀、512 张待反馈票据、单票 600 秒。单次输入最多 131073 Token 和 8192 个块。内存仍包括 Python、SQLite 与 JSON 对象开销。

| op | 关键输入和行为 |
|---|---|
| health | backend、epoch、stamp_ms、healthy、queue_ms、kv_fill、host_free_mib、disk_free_mib。由代理依据当前副本状态、限额内空闲量和磁盘错误填写。队列用毫秒，kv_fill 取 0 到 1。无可信健康数据不参与 |
| store / drop / clear | 绑定信息加 medium、rank、scope 和 hashes，非首段带 parent。按 GPU、CPU、STORAGE 分开。clear 清除该分片该范围，reset 清除整个控制进程索引 |
| predict | key、scope、base、stamp_ms、input_tokens、hashes。工具阶段增加 tool_remaining_ms 和独立 ticket。最终请求另用新票据，无等待时间 |
| feedback | key 或 ticket、backend、scope、input_tokens、cached_tokens。已知值须来自 source=engine，未知传 null。工具反馈还需 prefix_anchor 或明确声明 prefix_changed=true |
| stats | 返回提交、就绪、可核验消费、反馈覆盖和后端校准统计。缺证据的比例为 null |

在样例上逐副本校准 ms_per_token、read_ms、install_ms、overhead_ms、miss_penalty_ms 和 probability。读取时间按相同前缀长度区间、设备和负载标定，跨长度桶需分别配置。队列与读盘按可重叠估算，安装时间单计。按需路径与重算取较优值。预取再计入工具剩余时间、失败损失和固定开销。超过预算只预取已驻留部分后的连续片段，能掩盖的时间按片段比例限制。至少八条可评分工具反馈后，以平滑实际命中率下调配置概率。真实请求的缓存数量只用于校准，无法单独证明预取消费。

默认 kv_fill 达到 90% 时跳过副本。可用内存不足 2048 MiB 或存储余量低于 8192 MiB 时跳过磁盘建议。队列超过 50 ms 停止主动预取。以上余量和队列可在 source 中调整，按部署卷与工作区保留更大值。原始副本不可用、输入错误或状态过期时回退现有网关策略。文件系统健康、配额、I/O 拥塞和业务优先级由节点代理体现在 health 中。未知状态应关闭提示。

## Agent 提前回读和 Nexus

- 默认不下发。只有在独显 fs 后端安装时另外指定 `--agent-dir /absolute/private-path --vllm-python /path/to/python` 才生成只读提示适配器。该目录须私有、每个引擎独占，和存储、路由、安装目录分离，路径要足够短以容纳 Unix 套接字名。身份文件的 layout 必须有 groups=1、attention=full、准确的 block_tokens。引擎须能从安装前缀导入 kvshadow。仅接受 vLLM 0.35.0 的[分层管理器接口](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/kv_offload/tiering/manager.py)，版本或布局不匹配时不挂载，移除 AgentHints 即可保留原生 fs。
- 控制配置中只为本机目标 source 增加 agent_dir、layout="full-single-group"、cpu_mib 和 block_bytes。最后一项是引擎主层整块实际字节跨度，不能用单卡猜测。启动 `kv-shadow control CONFIG --dispatch`，并在工具阶段传入 0 到 3000 ms 以内的有效剩余时间。票据须全局唯一。工具返回时用最终请求的原生哈希核对预测命中边界的末块，作为 prefix_anchor。预测命中 480 Token、每块 16 时取下标 29，允许最终输入增长。边界变化时明确报告 prefix_changed 并停止归因。
- 只有预计比最佳按需方案再快超过 min_gain_ms（默认 5 ms）才通过本机私有非阻塞 Unix 数据报交给引擎。每次一个活动提示，间隔至少 250 ms。最多 128 块、32 MiB 和 CPU KV 池的 1/16，三者取小。实际主层再次独立检查。只调用引擎查找与回读，不写入第二份 KV，不固定块。引擎调度步才会处理消息，完全空闲时可能未及时唤醒。队列满、套接字故障、过期或不支持的请求可被跳过。下发不保证加载成功，已在进行的引擎 I/O 不由本工具取消。
- 提交成功 submitted、引擎就绪 ready、曾处于待加载 pending_to_ready、请求实际消费 consumed 分开报告。仅当引擎侧独立跟踪能证明 consumed_ticket 与原票据一致，consumed_tokens 等于预取片段，实际缓存覆盖该片段，并且同机 request_mono 晚于 ready_mono 时才承认。时间均为同一单调时钟的秒值。提交至就绪时间可从反馈结果导出。引擎明确报告 consumed_tokens=0 才作为已核验未消费。无跟踪时不要构造回执。coverage_pct 为已核验数除以提交数，consumption_pct 为已消费数除以已核验数。
- 最终请求只有存在完整前缀且预期至少节省 5 ms 和 5% 才建议切换。无证据时保持 native。明确验证目标支持实验参数后可设 load_cap_supported=true。输出的 kv_transfer_params.max_load_tokens 只限制超出 GPU 前缀的加载量，0 跳过外部加载。只作为内部建议，不写入用户请求。发往其他副本时不能复用该限制。
- 启用 `--nexus-dir /absolute/private-routes` 才会发布最终候选。已有 Nexus 端须提供当前模型与授权范围绑定的唯一请求 key，并按原协议查询本机 route.sock。源码根目录可运行 `python3 -B -m kvshadow.route /absolute/private-routes`。专用目录限单写者，最多 512 份短期建议。若不可用、键不匹配、过期或网关超时，网关必须沿用原路径。旧版协议只接收两个以上的 TP1 / TP8 候选。四 Rank Spark 可以做本地评估，不生成四台独立候选。没有自动改动 Nexus 配置或采集生产请求。
- 自描述事件的启用范围须受控，原始流可能带明文 Token。适配器只转发白名单内的匿名字段。控制进程、Nexus 目录、套接字和事件身份必须在同一可信边界。缓存元数据也要按租户隔离，不能把回执字段当作客户端签名。

## 真实成本与质量

监控用 `sample`。vLLM 抓取本机单模型 /metrics 两次增量，窗口 10 至 360 秒。计数重置、标签缺失、成功口径无法配平时不输出对应费用。引擎聚合命中不能分辨 Agent 提前读取。Spark 的原生磁盘恢复和 Session 复用分开记录，四个 rank 的同一笔推理组时间只计一次。

对照用 `kv-shadow benefit < paired.json`。按 examples/demo.py 的 evidence() 生成同结构输入，最大 4 MiB，每臂最多 4096 行。只处理并发 1、同一组硬件、同代际、同负载、同顺序的完整窗口。workload 绑定采样、缓存初态与工具等待轨迹，group 绑定硬件和副本，generation 绑定模型与构建。每条 pair 唯一，input_digest 和 output_digest 必须来自实际输入和输出的独立核验。成功只计 stop 或 length 且有输出。失败请求的时间仍计费。配对不齐、结果不一致、存在失败或同模式时不给节省率。

- source 区分 synthetic、isolated、business。数据生产者负责证明来源，字段本身不构成审计。baseline 与 candidate 的 mode 可为 recompute、demand、prefetch、adaptive。比较预取贡献用 demand 对 prefetch，其余参数一致。按需对自适应用于评估含拒绝、误报在内的策略总效果。
- wall_ms 为完整响应墙钟时间，decode_ms 为首 Token 至末 Token 的引擎时间，ttft_ms 为用户端首 Token。两臂相同费率下，使用 Σ(wall_ms − decode_ms) 计算 effective_prefill_saving_pct，反映同步非解码时间，含排队和恢复。TTFT 配对差为基线减候选。单组 TTFT 与 TPOT 在 20 条起报 P95，100 条起报 P99。可选顶层 slo 传 ttft_ms、tpot_ms 两个上限。缺少可计算 TPOT 时不推断达标 RPS。
- elapsed_s 为完整计费窗口，包含空闲、工具等待、失败与异步写回。每百万有效 Token 总成本为（group_hour × elapsed_s / 3600 + extra_cost）× 1000000 / 成功输入输出 Token 合计。命中输入只计一次。extra_cost 为同币种窗口额外电力、盘耗或网络等，已计入组价时显式填 0，未知留空。缺价不推断货币节省。同步耗时下降也可能伴随总费用上升。
- attribution 需独立引擎跟踪。prefetch 部分须在同一窗口换算为单调相对毫秒，满足 submit_ms ≤ ready_ms < request_ms，且实际消费票据、输入摘要、复用数量均能核对。只有全部配对成功、所有候选均有消费证据的非合成 demand 对 prefetch 才返回 prefetch_attributable=true。这代表具备归因所需证据，不能代替随机分组、统计显著性或业务验收。原生 vLLM 指标单独无法产生该凭据。

## 开发验证与限制

源码仓库测试入口如下。安装包只带业务代码和示例。

```sh
python3 -B -m unittest discover -s tests
python3 -B -m tools.bench_catalog
python3 -B -m bench.control
# 已安装对应 vLLM 的隔离 Python 环境，模拟 lookup，不加载模型
python3 -B -m bench.check_native
# 需配套的 Linux 测试二进制 kvroute.test 和 nexus-kv-publish
python3 -B -m bench.nexus_check --native
```

1.1 开发机 macOS / Python 3.12 合成回放，TP8、128K、每块 16 Token。纯索引 8192 块，100 次查询 P95 为 3.87 ms。完整控制面比较东侧空副本与西侧八分片，排除最后一块后验证 8191 块。每组预热 5 次再测 100 次，进程峰值 RSS 约 59 MiB（含基准数据），未开启 Nexus 写盘或真实引擎。

| 场景 | 决策 P50 | 决策 P95 | 含 JSON 解析 P95 |
|---|---:|---:|---:|
| 每轮清空近期前缀记录 | 4.43 ms | 5.17 ms | 6.60 ms |
| 相同前缀且索引无变更 | 1.66 ms | 2.32 ms | 3.75 ms |

以上只度量合成元数据。首次决策可能超过 5 ms，Nexus 采用预发布，不能在 5 ms 同步查询预算内等待完整预测。另用 0.35.0 官方管理器和工厂源码、模拟 CPU 和文件层检查任务提交和清理，用 Go 测试程序核对 Nexus 消息。这些测试没有启动生产或 GPU 推理。独立验收应固定模型与负载，在目标镜像分别验证冷启动、重复上下文、工具返回、长短混合、过期、低余量、重启、未命中、磁盘错误和回退。GB10 仅比较引擎原有路径。
