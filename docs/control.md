# KV Shadow 1.2 控制面与收益验收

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

从源码根目录或解压后的 1.2.0 包运行。示例只生成合成事件，未启用网络或预取。可把最后一段命令替换成已安装目录下的 kv-shadow。

```sh
python3 -B examples/demo.py | ./kv-shadow control examples/control.json.in
python3 -B examples/demo.py benefit | ./kv-shadow benefit
```

第一条包含两个副本的健康事件、八个分片和一次最终预测。预期 west 可用 480 / 512 Token，选择 demand。第二条故意让同样的缓存命中率产生不同的延迟和费用，预测外的合成对照输出 25 ms TTFT 差、25% 同步非解码时间差和 10% 整组成本差。字段 source=synthetic、prefetch_attributable=false。**这些数字只用于检查计算公式。**

## 原生事件接入

每个控制进程服务一个可信的模型兼容域。进程从标准输入读取 JSONL，每行最多 2 MiB，输出一行结果。建议由已有节点代理保持管道，不能逐请求重启。只接入已认证的引擎或内部 Agent，禁止透传客户端字段。也可在可信 Python 进程单线程调用 `Control(config).handle(event)`，退出时调用 `close()`。标准库即可。配套接口在 `kvshadow/vllm_events.py`，不包含自动订阅生产事件总线的服务。

1. 使用 vLLM 自己的分词、模板、cache_salt、哈希算法与一致的种子。控制端不从字符串推断 Token。只允许同模型权重、分词器、模板、KV 精度、哈希规则和实际可见域的副本进同一配置。不同并行组按 source 分开。配置 generation 是兼容域摘要，sources 各自的 generation 取安装 status 的存储代际。观察既有后端时由受信代理按等效清单生成。存储代际不同的事件须带 storage_generation。每次引擎重启更换 epoch，重建控制进程。
2. 目标 vLLM 开启 GPU 前缀缓存后，由引擎所有者单独确认事件开关。配置生成器设置 self_describing_kv_events，fs 打开 enable_kv_events。引擎还需在 `--kv-events-config` 设置 enable_kv_cache_events。原始事件可能包含 Token 和盐，须在可信边界内过滤。使用完整的 32 字节哈希，关闭整数截断。协议 2 从目标引擎实际配置读取各组布局。多模态、LoRA、额外前瞻 Token 与不兼容身份走原生路径。不要发送旧版 V2 自定义链。
3. 在引擎侧将已校验的绑定和 BlockStored / BlockRemoved / AllBlocksCleared 交给 `native_event(event, binding, block_tokens, layout=layout)`。绑定含 model、generation、storage_generation、epoch、backend、stamp_ms、rank、scope。scope 使用经授权的租户和 cache_salt 可见域摘要。每条事件归属必须可证明。若只有聚合事件，不可复制成八个 rank 冒充八卡证据。分片缺失时缩短命中前缀。流断开、丢序或清空缓存时立即发送 reset，废弃旧索引、健康和未核销提示。新建存储代际时重启控制进程。
4. 引擎请求已填好 block_hashes 后调用 `native_prefix(request, block_tokens, cache_salt=trusted_salt)`，只返回 input_tokens 和完整块哈希。至少保留最后一个 Token 由引擎计算。工具调用期间用已知的上一轮前缀，工具返回后用实际新请求重算。只持有会话标识或无法提前获得可信哈希时跳过。原生事件只证明近期可见，实际加载与失效校验由引擎负责。

## 引擎兼容性与现场差异

1.2 通过方法签名选择回读流程。参考[上游分层接口](https://github.com/vllm-project/vllm/blob/main/vllm/v1/kv_offload/tiering/base.py)和[0.35.0 管理器](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/kv_offload/tiering/manager.py)。版本号相同也可能使用不同接口。

| 对象 | 本轮只读核对 | 验证程度和启用条件 |
|---|---|---|
| 官方 0.35.0 | 旧接口，lookup 能发起回读 | 官方管理器与工厂在本地模拟主层和文件层通过 |
| 107 | DeepSeek V4.1 Flash，TP8，构建 gcde8b75cb，10 个物理组，跨度 8、32、64。已有分层连接器、8 GiB CPU 主层及本地 KVShadow 写入层 | 对应构建的工厂、请求上下文、管理器及事件类型在本地通过模拟回读与清理。保留已有写入者。未发现已启用的完整事件通道，需要可信的内部完成事件或等价证明 |
| 109 | Mistral Large 5，TP8，构建 g4cc0dd4cb，标记 0.35.0，混合模型，5 个物理组，跨度 256 | 核对接口签名和配置，属于显式 claim 流程。当前只开启 GPU 前缀缓存，未配置文件卸载，不能提前从 NVMe 回读。只有将来在隔离副本启用兼容分层后端并验证存储事件后才可使用主动提示 |

现场记录只对应本轮检查。两台机器的模型不兼容，必须分开配置。物理组不等于引擎实际卸载组，服务别名也不能代替模型身份。上述检查没有运行真实 GPU 推理或挂载新插件。没有验证特殊边界状态、额外前瞻、任意 Mamba 状态快照的恢复。只接收引擎能用标准完整块哈希和位置验证的组，其他情况保留原生行为。

新接口的 lookup 先发现候选，is_landing 排除已在途的块，claim_hits(promote=True) 提交剩余项。对竞争产生的已固定任务，即使部分拒绝也通过 JobResult 归还。MISS、拒绝、超时、重复提交、未知状态均不计为就绪。最多 128 次轮询，不自建调度线程。导入或签名失败时不应挂载该配置。已识别接口上，未知布局、目录冲突会关闭提示。仅有 ABI 自检不足以证明可以启动真实模型。

### 已有写入层的配置副本

只对受信、脱敏或私下保管的配置副本操作。输出完整继承原配置，可能含敏感字段。下面仅生成候选文件，不调用引擎。

```sh
umask 077
./kv-shadow hint-config --agent-dir /absolute/private-agent < original.json > candidate.json
```

- 限本地 OffloadingConnector、TieringOffloadingSpec 和一个可读 fs 或 KVShadow 层。已有 generation 时必须一致，否则另传 `--generation` 加 64 位存储摘要。拒绝多写入层、仅发送配置和 GB10。候选仅追加只读 `kvshadow_hint.agent_tier.AgentHints`，不自动启用事件、变更预算或新增写入。卸载配置时恢复原文件。
- 保留旧插件目录在 Python 搜索路径中的优先级，再追加安装前缀。107 原有的顶层 kvshadow.py 必须继续解析到原写入者。新提示和引擎内事件适配可从 `kvshadow_hint.agent_tier` 和 `kvshadow_hint.vllm_events` 导入，控制进程单独使用安装前缀。若生成全新独显 fs 配置，使用安装器的 `--agent-dir` 和 `--vllm-python`。源码构建可附加 `--vllm-root`，详见[安装说明](install.md)。
- 提示目录是独立的本机 0700 绝对路径，须与缓存、安装和路由目录分开，须足够短以容纳 Unix 套接字名。每个引擎独占一个目录。在隔离实例初始化时生成 0600 的 layout.json，已存在则不覆盖，正常结束只清理自己创建的文件。启动失败、异常退出或陈旧文件时先核对进程。勿从生产日志猜测布局。

### 协议 2 的接线

1. 从已就绪的引擎读取 layout.json。顶层 block_tokens 取 tokens_per_hash。将报告中的 protocol、groups、layout_id、block_tokens、generation、cpu_mib、block_bytes 合入对应 source 并保留兼容域顶层 generation。另配 agent_dir 和 backend（fs 或 arena）。上报的 block_bytes 取主层实际字节跨度。旧协议 1 的 layout="full-single-group" 只能和旧提示配对。
2. 每个 group 包含引擎原始 id、物理跨度乘 blocks_per_chunk 得到的 tokens 和按聚合块计数的 window，完整历史取 null。组号可以不连续。配置摘要和提示同时绑定布局，哈希粒度 8–4096 Token，组数 1–64。取所有组跨度的最小公倍数对齐末端，按每组跨度取块末哈希。窗口只检查活跃后缀，端点后退后重新核对所有窗口，32 轮内不收敛则返回零。
3. 事件接入由可信引擎侧完成。构造 `layout = Layout(report["block_tokens"], report["groups"])`，绑定 layout_id。公开事件用 `native_event(event, binding, layout.unit, layout=layout)`，必须有正确的 group_idx。小块拼接要求完整事件、start_token 已对齐和连续父链，禁止把占位事件当成整组证据。
4. 公开事件缺少混合组元数据时，可以在管理器已有的完成事件消费点把一份副本交给 `offload_events(event, binding, layout, request, cache_salt=trusted_salt)`。仅接受本地 OffloadingEvent。逐键解出原始组号，核对存储请求 ID、位置、原始块哈希、作用域和父链，再按组拆成连续记录。删除事件仍需可信作用域。禁止重复抽取管理器队列。没有可信归属、位置缺失或事件丢失时停止提示并 reset。
5. 默认逐 rank 收齐证据。只有已证明一次成功记录代表整个并行组时才可在 source 显式设 `evidence="engine_group"`，事件不带 rank，必须带 `complete_group=true` 和与 ranks 相同的 workers。它是上游受信约定，无法从普通聚合指标自动推导。不可和单卡事件混用。
6. 工具等待时提交预测。预留所有窗口组所需的剩余后缀，再按完整对齐步数填入全历史组。预算不够覆盖必要窗口或一个完整步则跳过。warm_tokens 只表示计划提前处理的区间，不能视为 TTFT 收益。协议 2 消费证明还要求引擎实测缓存覆盖整段预测命中。缺证据只报预测。

## 流协议和资源保护

以 examples/control.json.in 和 examples/demo.py 为可执行字段示例。所有摘要为 64 位小写十六进制。每行除 stats 外均需 model、generation。时间戳 stamp_ms 为 UTC 毫秒，健康与预测有效期小于 2 秒。配置绑定最多 32 个副本、每副本 1、4 或 8 个分片。控制进程只存内存索引，最多 65536 行、90 秒有效期、4 条近期前缀、32768 个共享哈希字符串、512 张待反馈票据、单票 600 秒。单次输入最多 131073 Token 和 16384 个哈希。控制索引不再维护重复的 SQLite 表，独立 catalog 服务仍可使用持久化模式。

| op | 关键输入和行为 |
|---|---|
| health | backend、epoch、stamp_ms、healthy、queue_ms、kv_fill、host_free_mib、disk_free_mib。由代理依据当前副本状态、限额内空闲量和磁盘错误填写。队列用毫秒，kv_fill 取 0 到 1。无可信健康数据不参与 |
| store / drop / clear | 绑定信息加 medium、rank、scope 和 hashes，非首段带 parent。按 GPU、CPU、STORAGE 分开。clear 清除该分片该范围，reset 清除整个控制进程索引 |
| predict | key、scope、base、stamp_ms、input_tokens、hashes。长输入可用 native_prefix 的 compact=True，改传 hashes_hex，将每个 64 字符哈希依次相连。两个字段互斥。工具阶段增加 tool_remaining_ms 和独立 ticket。最终请求另用新票据，无等待时间 |
| feedback | key 或 ticket、backend、scope、input_tokens、cached_tokens。已知值须来自 source=engine，未知传 null。工具反馈还需 prefix_anchor 或明确声明 prefix_changed=true |
| stats | 返回提交、就绪、可核验消费、反馈覆盖和后端校准统计。缺证据的比例为 null |

在样例上逐副本校准 ms_per_token、read_ms、install_ms、overhead_ms、miss_penalty_ms 和 probability。读取时间按相同前缀长度区间、设备和负载标定，跨长度桶需分别配置。队列与读盘按可重叠估算，安装时间单计。按需路径与重算取较优值。预取再计入工具剩余时间、失败损失和固定开销。超过预算只预取已驻留部分后的连续片段，能掩盖的时间按片段比例限制。至少八条可评分工具反馈后，以平滑实际命中率下调配置概率。真实请求的缓存数量只用于校准，无法单独证明预取消费。

默认 kv_fill 达到 90% 时跳过副本。可用内存不足 2048 MiB 或存储余量低于 8192 MiB 时跳过磁盘建议。队列超过 50 ms 停止主动预取。以上余量和队列可在 source 中调整，按部署卷与工作区保留更大值。原始副本不可用、输入错误或状态过期时回退现有网关策略。文件系统健康、配额、I/O 拥塞和业务优先级由节点代理体现在 health 中。未知状态应关闭提示。

## Agent 提前回读和 Nexus

- 默认不下发。只有提供引擎私有提示目录、通过接口检查并显式开启调度才允许回读。
- 为本机对应 source 配置协议 2 的运行期信息。启动 `kv-shadow control CONFIG --dispatch`，并在工具阶段传入 0 到 3000 ms 以内的有效剩余时间。票据须全局唯一。工具返回时用最终请求的原生哈希核对预测命中边界的末块，作为 prefix_anchor。预测命中 480 Token、每块 16 时取下标 29，允许最终输入增长。边界变化时明确报告 prefix_changed 并停止归因。
- 只有预计比最佳按需方案再快超过 min_gain_ms（默认 5 ms）才通过本机私有非阻塞 Unix 数据报交给引擎。每次一个活动提示，间隔至少 250 ms。最多 128 块、32 MiB 和 CPU KV 池的 1/16，三者取小。实际主层再次独立检查。只调用引擎查找与回读，不写入第二份 KV。若原生接口临时固定块，将完成任务交还管理器释放。引擎调度步才会处理消息，完全空闲时可能未及时唤醒。队列满、套接字故障、过期或不支持的请求可被跳过。下发不保证加载成功，已在进行的引擎 I/O 不由本工具取消。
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

## 128K 首次决策

本地 macOS、Python 3.12，输入 131072 Token。只度量合成元数据。1.1.0 在本轮同机复测中，原始单组基准首次决策 P95 为 6.78 ms，含解析为 8.46 ms。1.2.0 的基准让写入事件也经过独立 JSON 编解码，不依赖跨分片共享 Python 对象。

```sh
python3 -B -m bench.control
python3 -B -m bench.control --profile hybrid5
python3 -B -m bench.control --profile mixed10
python3 -B -m bench.control --profile mixed10 --compact
python3 -B -m bench.control --profile mixed10 --compact --fork --batch 128
```

每项独立起进程 3 轮，表内为每轮 P95 的最小值和最大值。每轮预热 5 次，再统计 100 次。西侧是有完整 TP8 写入证据的模拟副本，东侧无缓存。每次 fresh 清空查询产生的近期命中记录，重新解析输入并使用不同票据，保留已摄取的存储元数据。首次指索引就绪后的第一次决策。分片写入产生的连续段、最多四份已验证哈希序列只用于加快逐项比对，任何驻留证据仍由各自命名空间、分片掩码、父链、时效和窗口决定。删除、清空、改写或淘汰会使对应命中加速记录失效。未建索引、频繁驱逐、无可复用哈希和更大副本数需另测。

| 128K 合成场景 | 命中 Token | 首次决策 P95 毫秒 | 加 JSON 解析 P95 毫秒 | 最高进程 RSS MiB |
|---|---:|---:|---:|---:|
| 单组 16，原数组 | 131056 | 0.54–0.57 | 2.06–2.15 | 56.0 |
| 5 组 256，原数组 | 130816 | 0.33–0.37 | 0.42–0.55 | 26.3 |
| 10 组混合，原数组 | 131008 | 1.81–2.24 | 4.51–5.25 | 109.6 |
| 10 组混合，紧凑格式 | 131008 | 1.66–1.87 | 3.42–3.61 | 127.5 |
| 10 组紧凑，每 128 块一次写入，每轮替换末尾 4K | 126976 | 2.43–3.52 | 4.06–5.49 | 124.1 |

混合 10 组以 8 为哈希单位，跨度为八个 32、一个 64 和一个 8，共 51190 行。两种多组模拟均将第一个组设为四块窗口，其余按全历史处理。使用现场观察的物理跨度构造压力样本，不代表真实卸载布局。峰值 RSS 包含解释器、测试数据、消息和索引，不能作为服务硬上限。计时从解析完成至 Control.handle 返回，加解析列从 json.loads 开始。未含引擎取哈希、构造消息、进程通信、Nexus 发布、排队、磁盘加载或推理。首次决策在以上各轮均小于 5 ms，含解析和端到端链路没有该保证。Nexus 继续采用预发布。

独立验收固定模型和负载，在目标镜像另验工具提前量、混合上下文、重复提示、低余量、重启、磁盘错误和回退。对照引擎原生按需恢复并收集真实消费回执。GB10 仅比较引擎原有路径。
