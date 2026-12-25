# KV Shadow 1.3 控制面与收益验收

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

从源码根目录或解压后的 1.3.5 包运行。示例只生成合成事件，未启用网络或预取。可把最后一段命令替换成已安装目录下的 kv-shadow。

```sh
python3 -B examples/demo.py | ./kv-shadow control examples/control.json.in
python3 -B examples/demo.py benefit | ./kv-shadow benefit
python3 -B examples/demo.py three-arm | ./kv-shadow benefit
```

第一条包含两个副本的健康事件、八个分片和一次最终预测。预期 west 可用 480 / 512 Token，选择 demand。第二条故意让同样的缓存命中率产生不同的延迟和费用，预测外的合成对照输出 25 ms TTFT 差、25% 同步非解码时间差和 10% 整组成本差。字段 source=synthetic、prefetch_attributable=false。**这些数字只用于检查计算公式。**

## 原生事件接入

每个控制进程服务一个可信的模型兼容域。进程从标准输入读取 JSONL，每行最多 2 MiB，输出一行结果。建议由已有节点代理保持管道，不能逐请求重启。只接入已认证的引擎或内部 Agent，禁止透传客户端字段。也可在可信 Python 进程单线程调用 `Control(config).handle(event)`，退出时调用 `close()`。标准库即可。配套接口在 `kvshadow/vllm_events.py`，不包含自动订阅生产事件总线的服务。

1. 使用 vLLM 自己的分词、模板、cache_salt、哈希算法与一致的种子。控制端不从字符串推断 Token。只允许同模型权重、分词器、模板、KV 精度、哈希规则和实际可见域的副本进同一配置。不同并行组按 source 分开。配置 generation 是兼容域摘要，sources 各自的 generation 取安装 status 的存储代际。观察既有后端时由受信代理按等效清单生成。存储代际不同的事件须带 storage_generation。每次引擎重启更换 epoch，重建控制进程。
2. 目标 vLLM 开启 GPU 前缀缓存后，由引擎所有者单独确认事件开关。配置生成器设置 self_describing_kv_events，fs 打开 enable_kv_events。引擎还需在 `--kv-events-config` 设置 enable_kv_cache_events。原始事件可能包含 Token 和盐，须在可信边界内过滤。使用完整的 32 字节哈希，关闭整数截断。协议 2 从目标引擎实际配置读取各组布局。多模态、LoRA、额外前瞻 Token 与不兼容身份走原生路径。不要发送旧版 V2 自定义链。
3. 在引擎侧将已校验的绑定和 BlockStored / BlockRemoved / AllBlocksCleared 交给 `native_event(event, binding, block_tokens, layout=layout)`。绑定含 model、generation、storage_generation、epoch、backend、stamp_ms、rank、scope。scope 使用经授权的租户和 cache_salt 可见域摘要。每条事件归属必须可证明。若只有聚合事件，不可复制成八个 rank 冒充八卡证据。分片缺失时缩短命中前缀。流断开、丢序或清空缓存时立即发送 reset，废弃旧索引、健康和未核销提示。新建存储代际时重启控制进程。
4. 引擎请求已填好 block_hashes 后调用 `native_prefix(request, block_tokens, cache_salt=trusted_salt)`，只返回 input_tokens 和完整块哈希。至少保留最后一个 Token 由引擎计算。工具调用期间用已知的上一轮前缀，工具返回后用实际新请求重算。只持有会话标识或无法提前获得可信哈希时跳过。原生事件只证明近期可见，实际加载与失效校验由引擎负责。

## 引擎兼容性与现场差异

1.3 通过方法签名选择回读流程。参考[上游分层接口](https://github.com/vllm-project/vllm/blob/main/vllm/v1/kv_offload/tiering/base.py)和[0.35.0 管理器](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/kv_offload/tiering/manager.py)。版本号相同也可能使用不同接口。

| 对象 | 本轮只读核对 | 验证程度和启用条件 |
|---|---|---|
| 官方 0.35.0 | 旧接口，lookup 能发起回读 | 官方管理器与工厂在本地模拟主层和文件层通过 |
| 107 | DeepSeek V4.1 Flash，TP8，构建 gcde8b75cb，10 个物理组，跨度 8、32、64。已有分层连接器、8 GiB CPU 主层及本地 KVShadow 写入层 | 对应构建的工厂、请求上下文、管理器及事件类型在本地通过模拟回读与清理。保留已有写入者。未发现已启用的完整事件通道，需要可信的内部完成事件或等价证明 |
| 109 | Mistral Large 5，TP8，构建 g4cc0dd4cb，标记 0.35.0，混合模型，5 个物理组，跨度 256 | 已在同镜像独立验证原生 claim 回读，插件另做本地状态回放。当前只开启 GPU 前缀缓存，未配置文件卸载，不能提前从 NVMe 回读。只有将来在隔离副本启用兼容分层后端并验证存储事件后才可使用主动提示 |

现场记录只对应本轮检查。两台机器的模型不兼容，必须分开配置。物理组不等于引擎实际卸载组，服务别名也不能代替模型身份。上述检查没有运行真实 GPU 推理或挂载新插件。没有验证特殊边界状态、额外前瞻、任意 Mamba 状态快照的恢复。只接收引擎能用标准完整块哈希和位置验证的组，其他情况保留原生行为。

新接口的 lookup 先发现候选，is_landing 排除已在途的块，claim_hits(promote=True) 提交剩余项。对竞争产生的已固定任务，即使部分拒绝也通过 JobResult 归还。MISS、拒绝、超时、重复提交、未知状态均不计为就绪。最多 128 次轮询，不自建调度线程。导入或签名失败时不应挂载该配置。已识别接口上，未知布局、目录冲突会关闭提示。仅有 ABI 自检不足以证明可以启动真实模型。

### 109 引擎回读验证

核对运行容器与同一镜像隔离进程实际使用的卸载模块。按相对路径排序，对每个 Python 文件追加路径、空字节、文件 SHA-256 的原始字节，再取总 SHA-256。两侧 76 个文件摘要相同。实验限定 1 个 CPU 核、3 GiB 容器内存、只读根目录、无网络、无 GPU、无宿主目录挂载。存储使用临时 tmpfs，不触及模型或线上缓存。

| 层次 | 验证和结论 |
|---|---|
| 引擎原生回读 | 109 对应的 vLLM 工厂实际生成文件层与 4 MiB CPU 主层。写入 5 个 4096 字节合成块，关闭写入者后新建空主层。通过原生只读层的父接口触发回读。五组经历 RETRY、HIT_PENDING、HIT，claim 受理 5 项，完整回读 20480 字节，逐块一致。另查不存在的块返回 MISS，收尾无在途任务 |
| 提示适配器 | 本地 tests/test_readback.py 按观测到的五组状态和缺块路径回放，验证只提交一次 claim、回执与释放。1.3.4 另通过标准模块名加载实际 AgentHints，以模拟父接口验证只读配置、重复等待、布局绑定、单次 claim 和套接字释放。未将项目源码放入 109 的镜像，未完成同进程插件联调 |
| 业务边界 | TP8 为配置元数据，没有加载模型、分配 GPU 或执行八卡恢复。临时文件系统无法代表 NVMe 直接 I/O。未测真实业务 TTFT 和 Prefill 成本收益 |

源码仓库提供独立验收入口 `python3 -B -m bench.native_readback --expect-sha256 <目标卸载目录摘要>`，在已有目标依赖、无 GPU 的一次性独显测试环境运行。使用明确的 vLLM 源码路径并核对摘要，同版本号的已安装包可能加载不同实现。此命令针对显式 claim 接口，使用原生文件写入、全新 CPU 主层和真实 AgentHints 适配器，输出 `kv-shadow.readback.v1`。1.3.4 还会检查插件源码路径、是否禁写、运行时配置与实际布局，避免误测其他版本或旧的 layout.json。通过时 plugin_in_target_process=true 仅指隔离验证进程，nvme_measured 与 gpu_inference 均为 false。不复用既有文件或套接字，不作为生产启动步骤。GB10 在导入引擎或建立测试缓存前拒绝运行。源码仓库 docs/validation/native-109.json 记录的是上表的分段验证，不能用作该命令已在 109 通过的证明。

**1.3.5 的独立回读命令** 同一套 Python 实现可从解压包、安装目录或 Nexus 节点代理调用。以下摘要来自之前记录的 109 镜像，仅适用于该版本的卸载模块。操作前需独立确认目标构建。源码目录参数仅在目标从源码树加载时传入。

```sh
./kv-shadow readback --vllm-python "$ENGINE_PYTHON" --vllm-root "$ENGINE_SOURCE" \
  --vllm-sha256 59f63ebd7c600a6c290afb14f70b7797608c63451ee2155577fe82697241442f
```

- 此命令针对带 claim 接口的独显引擎，在已有依赖的独立验证环境中运行。传入受信任的绝对路径，使用与目标相同的镜像和源码。子进程隐藏 GPU，只用临时目录、合成内容和 4 MiB 主层配置，默认 90 秒超时。启动 vLLM Python 环境仍有额外开销。禁止把此测试当作常驻服务或在 GB10 执行。
- Nexus 检查退出码为 0、单行 JSON 中 ok=true、action=readback、schema=kv-shadow.readback.v1 及预期源码摘要。完全通过须同时满足初始主层为空、五组共 20480 字节逐块一致、待加载转就绪、缺块未误报、没有在途任务、插件已在同一隔离进程加载。安装导入回执、旧的分段验证文件均不能替代本结果。
- 新增的 tests/test_engine.py 使用模拟 vLLM 接口、实际 AgentHints、临时文件和 Unix 套接字，运行发行入口并注入错误摘要、损坏块及进程中断。它验证程序能拒绝坏结果。开发机未提供 109 的完整镜像或同摘要源码树，本次未在目标引擎运行新命令。107 的现有写入层也不适用此五组断言。未新增八卡测量数据。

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
- 提交成功 submitted、引擎就绪 ready、曾处于待加载 pending_to_ready、请求实际消费 consumed 分开报告。仅当引擎侧独立跟踪能证明 consumed_ticket 与原票据一致，consumed_tokens 等于预取片段，实际缓存覆盖该片段，并且同机 request_mono 晚于 ready_mono 时才承认。时间均为同一单调时钟的秒值。提交至就绪时间可从反馈结果导出。1.3.4 要求引擎明确报告 consumed_tokens=0、已知 cached_tokens 以及提交至反馈之间的 request_mono 才作为已核验未消费。缺请求时刻时该次消费结果为未知。若同时提供 key 和 ticket，两者须对应同一次预测。工具返回后请求变化可只用原预测 ticket 和核准的前缀边界。就绪回执的待加载标记须为布尔值，未来时刻或格式错误的回执不计入统计。1.3.5 对反馈中显式提供的 epoch、storage_generation、layout_id 逐一核对。任何冲突都不结算、不更新命中概率，原票据可继续等待正确反馈。未带这些字段的旧发送端仍依赖受信的单代际控制流。无跟踪时不要构造回执。coverage_pct 为已核验数除以提交数，consumption_pct 为已消费数除以已核验数。
- 最终请求只有存在完整前缀且预期至少节省 5 ms 和 5% 才建议切换。无证据时保持 native。明确验证目标支持实验参数后可设 load_cap_supported=true。输出的 kv_transfer_params.max_load_tokens 只限制超出 GPU 前缀的加载量，0 跳过外部加载。只作为内部建议，不写入用户请求。发往其他副本时不能复用该限制。
- 启用 `--nexus-dir /absolute/private-routes` 才会发布最终候选。已有 Nexus 端须提供当前模型与授权范围绑定的唯一请求 key，并按原协议查询本机 route.sock。安装后可用 `kv-shadow route /absolute/private-routes`。专用目录限单写者，最多 512 份短期建议。若不可用、键不匹配、过期或网关超时，网关必须沿用原路径。旧版协议只接收两个以上的 TP1 / TP8 候选。四 Rank Spark 可以做本地评估，不生成四台独立候选。没有自动改动 Nexus 配置或采集生产请求。
- 自描述事件的启用范围须受控，原始流可能带明文 Token。适配器只转发白名单内的匿名字段。控制进程、Nexus 目录、套接字和事件身份必须在同一可信边界。缓存元数据也要按租户隔离，不能把回执字段当作客户端签名。

## 本机写入与回退

1.3.4 提供两个可选的前台入口。由节点代理按需分别启动，使用各自的绝对路径和已存在的私有 0700 目录。两个目录都要在安装目录与引擎缓存之外。V6 的 `publish.sock` 接收可信网关发送的预测请求及结算回执，只输出汇总。路由响应器在 `route.sock` 上读取 `control --nexus-dir` 发布的短期建议。两条路径可独立使用。下列命令需分别运行并持续读取标准输出。

```sh
KV="$HOME/.kv-shadow/kv-shadow"
"$KV" agent-sink "$V6_DIR" --binary "$SHADOW_IDS" --tokenizer "$TOKENIZER" \
  --sha256 "$TOKENIZER_SHA256" --model "$MODEL" --drain-seconds 10
"$KV" route "$ROUTE_DIR"
```

1.3.5 在调用分词程序前核对外层与请求内模型、作用域、输入长度范围及票据唯一性。重复或错误预测只计 skipped，不影响原有待结票据。分词返回后仍需逐项验证 Token ID 和实际长度。

网关使用每连接一条以换行结束的 JSON。V6 单帧上限 3 MiB，读取总时限 500 ms。反馈只包含 ticket、count、cached。与请求混合、重复字段或计数冲突的反馈不会消耗有效票据。路由查询只包含 key、model，限 2048 字节和 30 ms。网关自身可以设置更短的等待上限。路由建议应包含 2 至 32 个不同后端，同一输入长度，每个候选至少保留最后一个 Token 计算。无法核验的文件不作为有效建议返回或覆盖。仍须使用专用目录，符合完整协议的文件会被当作短期建议处理。

1.3.1 对 `control --nexus-dir` 和 `kvshadow.publish` 使用同一套目录独占锁。前台命令从启动到结束持锁，单次 Python 发布在调用期间持锁。目录不可与 V6 接收目录、引擎目录或安装目录混用。第二个写入者立即失败。进程退出释放锁，不写 PID 文件。发布前核对目录身份，拒绝被替换的目录、符号链接和多重硬链接。读取路由建议的 `kvshadow.route` 可与写入者并行。重复绑定失败和退出清理均保留其他进程的套接字及同名普通文件。

1. 在支持目录 flock 的本地文件系统使用各自的 0700 专用目录。同一机器的参与进程都要支持这套约定。它不能协调旧进程、多机共享卷或 Nexus 自身的会话写入。
2. 切换前先暂停可选的旁路输入，保持网关原有回退路径。等待反馈，检查控制流的 `stats.pending` 和 V6 聚合的 `pending`。已过期且未完成的票据没有收益证据。关闭 JSONL 的写端，读取剩余结果，等待进程退出。Python 嵌入方执行 `close()`，关闭后不再接受事件。
3. 两个前台入口在绑定后输出 `state=ready`。这表示套接字可用，分词正确性仍需独立验证。向接收器父进程发送 SIGTERM。V6 完成已开始的分词，拒绝新预测，进入 `draining`，继续接收原票据的回执。等待上限从首次信号起算，默认 10 秒，可设 1 至 600 秒。重复信号不续期。正在进行的分词管道另有 5 秒读写总时限，关闭子进程还可等待 1 秒。监督程序需为这些操作预留时间，避免同时终止子进程。
4. V6 和控制流各自在内存中对最近签发的 512 个票据去重。重复票据不会改写已验证的会话前缀，非法计数或矛盾的消费证据不会消耗仍有效的票据。V6 的 `cached=null` 和控制流的 `cached_tokens=null` 按未知结算，零命中单独计分。仍须由发送方保证票据唯一。票据和预测索引不会跨进程迁移。
5. V6 若已无待处理票据，输出 `drained`，正常退出。票据超过 600 秒按 expired 计，未知和过期均不计成功，pending 归零也不代表每张票据都收到反馈。即使没有新流量，过期也会刷新汇总。仍有待处理票据且超时时，输出 `timed_out`、`ok=false` 和剩余数量，退出码为 1。路由响应器收到 SIGTERM 后结束当前处理，输出 `stopped`。未开始处理的连接可能关闭。代理须核对最终状态并等待进程退出，再确认目录锁已释放。
6. 回退时保留外部目录和 summary.json，给恢复的版本分配新接收目录。接收器拒绝覆盖原有汇总，文件消失、被替换或被修改时停止。确认新进程就绪，再由部署者恢复旁路输入。不要仅凭套接字文件存在就判断进程健康，异常退出遗留的文件需另行核对归属。

以上是 KV Shadow 本机进程约定。断网 Linux 回归使用现有 Nexus Go 测试程序和替身分词器，验证三条合成消息的回执配对、未知计数、反馈顺序和路由接口。另用安装后的命令测试信号、超时、锁冲突及外部数据保留。未在 CN102 切换生产 Agent，也未验证生产连接排空。

## 采样窗口与计费

1.3.2 在单模型 `/metrics` 端点内，按指标名与完整标签的规范化摘要跟踪每条时间序列。标签顺序不影响匹配。只有精确的 `source` 和 `finished_reason` 标签参与来源与成功分类。除既有模型名及汇总字段外，新增的本地基线只保留摘要、计数器类别和数值。摘要仍属于内部元数据。HTTP 响应最大 4 MiB，单条受跟踪指标最多 16384 个字符，每次最多跟踪 2048 条序列，历史 30 个窗口不重复保存序列明细。

- 新旧快照没有可比基线、序列增减、单条累计值回退或某组命中增量大于查询增量时，`interval` 为空。读到重复序列或超过限制时采样不可用。缺少活跃组的命中计数器时，省略 `prefix_hit_pct`，缺值不按零计算。
- 费用需按标签组分别核对成功请求数、输入和输出请求计数以及 Token 总量。核对时合并完成原因，拒绝其他结束类型的增量。单组不一致时即使全端点总量相等也不出费用，防止多个引擎的差错互相抵消。分组依赖端点导出的标签。上游已聚合成单条序列时，无法判断隐藏在聚合值中的独立重启或副本更替。
- 两次抓取之间，单个计数器重置后若已增长至原值以上，单靠计数无法检测。采样报告只反映该窗口的观测和整组成本，不证明预取收益。

## 真实成本与质量

监控用 `sample`。vLLM 抓取本机单模型 /metrics 两次增量，窗口 10 至 360 秒。计数重置、标签缺失、成功口径无法配平时不输出对应费用。引擎聚合命中不能分辨 Agent 提前读取。Spark 的原生磁盘恢复和 Session 复用分开记录，四个 rank 的同一笔推理组时间只计一次。

对照用 `kv-shadow benefit < paired.json`。按 examples/demo.py 的 evidence() 生成同结构输入，最大 4 MiB，每臂最多 4096 行。只处理并发 1、同一组硬件、同代际、同负载、同顺序的完整窗口。workload 绑定采样、缓存初态与工具等待轨迹，group 绑定硬件和副本，generation 绑定模型与构建。每条 pair 唯一，input_digest 和 output_digest 必须来自实际输入和输出的独立核验。成功只计 stop 或 length 且有输出。失败请求的时间仍计费。配对不齐、结果不一致、存在失败或同模式时不给节省率。

- source 区分 synthetic、isolated、business。数据生产者负责证明来源，字段本身不构成审计。baseline 与 candidate 的 mode 可为 recompute、demand、prefetch、adaptive。比较预取贡献用 demand 对 prefetch，其余参数一致。按需对自适应用于评估含拒绝、误报在内的策略总效果。
- wall_ms 为完整响应墙钟时间，decode_ms 为首 Token 至末 Token 的引擎时间，ttft_ms 为用户端首 Token。两臂相同费率下，使用 Σ(wall_ms − decode_ms) 计算 effective_prefill_saving_pct，反映同步非解码时间，含排队和恢复。TTFT 配对差为基线减候选。单组 TTFT 与 TPOT 在 20 条起报 P95，100 条起报 P99。可选顶层 slo 传 ttft_ms、tpot_ms 两个上限。缺少可计算 TPOT 时不推断达标 RPS。
- elapsed_s 为完整计费窗口，包含空闲、工具等待、失败与异步写回。每百万有效 Token 总成本为（group_hour × elapsed_s / 3600 + extra_cost）× 1000000 / 成功输入输出 Token 合计。命中输入只计一次。extra_cost 为同币种窗口额外电力、盘耗或网络等，已计入组价时显式填 0，未知留空。缺价不推断货币节省。同步耗时下降也可能伴随总费用上升。
- attribution 需独立引擎跟踪。prefetch 部分须在同一窗口换算为单调相对毫秒，满足 submit_ms ≤ ready_ms < request_ms，且实际消费票据、输入摘要、复用数量均能核对。按请求顺序校验串行时间线，已知请求区间不可重叠，其间也要容纳未标时的请求。只有全部配对成功、每对 cached_tokens 已知且相同、所有候选均有消费证据的非合成 demand 对 prefetch 才返回 prefetch_attributable=true。复用量不等或基线未知时仍可比较整体策略，但不能把差异单独归给提前读取。该标记只代表具备归因所需证据，不能代替随机分组、统计显著性或业务验收。原生 vLLM 指标单独无法产生该凭据。

1.3.5 要求单 Token 成功响应的 decode_ms 为 0，因为首个和最后一个输出 Token 相同。仅含一枚 Token 时不计算 TPOT 和达标 RPS。回归样例中两臂同为 125 ms，候选误填 120 ms 解码曾得出 96% 的虚假同步时间节省。现在拒绝矛盾输入，双方正确填 0 时节省率为 0。slo 只允许 ttft_ms、tpot_ms 两项。pending_to_ready 只能为布尔值或未知，报告 true 时须有 ready_ms。

### 三组对照

第三条演示命令保留按需恢复与预取两组数据，再加入同一请求的完整重算。这里预取比按需恢复节省 10% 费用，但比重算多花 12.5%，配对 TTFT 也比重算慢 25 ms。三项 `candidate_beats_both` 均为 false。示例刻意设置这种反例，不能外推到生产。

- 两组输入继续返回 `kv-shadow.benefit.v1`。增加顶层 `recompute` 后返回 `kv-shadow.benefit.v2`。三个对象 `recompute`、`baseline`、`candidate` 的 mode 依次为 recompute、demand、prefetch 或 adaptive。见 `examples/demo.py` 中的 `three_arm_evidence()`。总输入仍限 4 MiB。拒绝重复 JSON 字段和非有限数。
- 三组每个成功请求都要有引擎返回的 cached_tokens。重算必须为 0，有正命中时拒绝输入。三组的标识、请求顺序、输入、输出及成功条件一起检查。缺失复用证据或配对失败时保留各组观测，所有组间差值与胜负均留空。两组输入中，重算缺失复用证据同样不出差值。
- `comparisons` 分别给出 `recompute_to_demand`、`demand_to_candidate` 和 `recompute_to_candidate`。正值表示后者节省。只有第二项在固定预取时可能满足提前读取归因条件。其余差值可比较整体策略，可能同时包含复用量、恢复耗时和决策的变化。
- `cost_saved_per_million` 用未取整的两个窗口总费用之差除以相同的有效 Token 数，再乘一百万。缺额外费用或组价则留空。不同费率仍给出账单差，并标出 `same_rate=false`，此时不判断策略的费用胜负。两边均未给费率时仍可比较同步时间。
- `candidate_beats_both` 分别检查配对 TTFT 差的中位数、有效 Prefill 时间节省率和总费用节省率。对两个基准都严格为正才为 true，持平或有一方更优则为 false，缺证据为 null。它描述本组样本，未做显著性检验，不会自动修改路由。

两种版本都把引擎明确反馈的零消费和没有回执分开。已提交票据的负反馈须有成功请求、引擎来源、相符输入摘要、已知复用量、提交与请求时间以及明确的零 Token。缺失则计入 `unresolved`。已提供的时刻须在窗口内，不能颠倒提交顺序、挤占前序请求或让请求跨出窗口，输入摘要冲突时拒绝。迟到的完成不算提前消费。`resolution_pct` 为有结果票据占已提交票据的比例，`consumption_pct` 只在有结果的票据内计算，两者需同时查看。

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

### 测量标准

从 UTF-8 JSONL 字节进入 `kvshadow.wire.decode` 开始计时，到 `Control.handle` 返回为止。与命令行流处理共用代码，计入 JSON 解码、输入校验、跨组匹配、成本选择和票据创建。每次重新构造完整报文，使用不同票据，清空由查询产生的 recent 缓存。索引和写入时校验的哈希仍在内存。首次指**已有存储证据、尚未缓存查询结果**。不计发送端序列化、管道读取、Nexus 发布、磁盘 I/O、GPU 推理及建索引。该指标不等于用户 TTFT。

在源码根目录运行下列命令。首条为固定验收，单个场景也可设置阈值并对比普通 JSON 解码。

```sh
python3 -B -m bench.acceptance
python3 -B -m bench.control --profile mixed10 --fork --batch 128 --compact --gate-ms 5
python3 -B -m bench.control --profile mixed10 --fork --batch 128 --compact --reference
```

输出采用 `kv-shadow.acceptance.v1` 和 `kv-shadow.control-bench.v1`。固定验收每项启动三个独立进程，每轮先预热 5 次，再统计 100 次首次决策。P95 取排序后第 95 个样本。每轮必须完整命中预期边界，且含解析 P95 严格小于 5 ms。任何一轮未达标都会返回非零退出码。每项还另测 100 次保留 recent 的请求，验收只看首次决策。初版结果保存在源码仓库 docs/validation/control-1.3.0.json。

### 1.3.5 回归

同一台 macOS x86_64 开发机，Python 3.12.13。六项各三轮共 1800 次首次决策，18 轮均低于 5 ms，最高 P95 1.6201 ms，出现在末尾变化的无空格数组。该结果只验证已有索引上的合成决策开销。本版未改变决策热路径。

### 1.3.4 本地复验

在 macOS x86_64、Python 3.12.13 上连续执行两次完整验收。每次六项各三轮，共 3600 次计时，36 轮均通过。第一次最高 P95 为 1.4465 ms，第二次为 1.5757 ms。两次最慢的都是末尾变化的紧凑哈希。第一批的[逐轮明细](validation/control-1.3.4.json)包含命中边界、样本数和进程峰值，最高 RSS 146.3 MiB，含模拟引擎输入与索引。

同一开发机复测改动前的代码时，曾有一轮无空格数组 P95 到 9.4529 ms。取消空介质的整组投影、按跨度直接核对滑窗活跃块后，仍有轮次达到 5.1783 ms。最终在全部副本均声明组布局时，直接从校验过的前缀和新尾部按位置取值，避免额外拼出完整列表。混用旧协议的副本继续走原列表路径。保留原有分片完整性、父链、时效和尾部去重校验。没有放宽测试门槛。不同轮次会受主机负载影响，不能把上述最大值之比当作加速倍数或线上时延保证。

### 1.3.0 本地结果

macOS x86_64，Python 3.12.13，输入 131072 Token，比较无缓存副本与八分片写入证据完整的合成副本。5 组跨度均为 256。10 组跨度为八个 32、一个 64 和一个 8，哈希粒度为 8，共 51190 行。每个模拟布局的第一组为四块窗口。输入始终保留至少最后一个 Token 供引擎计算。表中给出三轮各自 P95 的范围，单位为毫秒。

| 场景 | 命中 Token | 含解析首次决策 P95 | 最高进程 RSS MiB |
|---|---:|---:|---:|
| 5 组，数组 | 130816 | 0.32–0.42 | 28.4 |
| 10 组，数组 | 131008 | 0.73–0.75 | 125.3 |
| 10 组，紧凑哈希 | 131008 | 0.70–0.77 | 132.7 |
| 10 组，末尾变化，数组 | 126976 | 1.43–1.69 | 122.7 |
| 10 组，末尾变化，紧凑哈希 | 126976 | 1.72–1.88 | 128.0 |
| 10 组，末尾变化，无空格数组，scope 在末尾 | 126976 | 1.44–1.73 | 123.1 |

1.3.3 在本机 macOS 上用 Python 3.12.13 复测上述六项，每项三轮。末尾变化的数组、紧凑哈希和无空格数组各自最慢一轮含解析 P95 为 2.0347、2.8423、2.2777 ms。18 轮全部通过。此次改动集中在离线归因与对照，未修改决策热路径，轮次波动不能解释为推理加速。

此前还在断网 Linux x86_64 临时容器内独立复测一轮，限制 2 核、850 MiB。末尾变化时，紧凑哈希和无空格数组的含解析 P95 分别为 1.47 和 1.58 ms，最高进程 RSS 分别为 65.3 和 66.1 MiB。

末尾变化的场景按每次 128 块写入，每次请求替换末尾 4096 Token。1.2.0 同机复测中，该场景紧凑哈希 P95 为 5.51 ms，数组为 6.43 ms。进程峰值含解释器、模拟数据、输入及索引，不能用作生产内存硬上限。尚未证明无共同前缀、任意字段排版、频繁淘汰、更多副本和其他硬件上也能满足该耗时。

### 解析与索引边界

- 保持原有 JSONL 协议，不依赖第三方解析库。支持 `hashes` 和 `hashes_hex` 二选一。优先使用 UTF-8 单行对象，scope 与哈希字段放在报文头尾的短元数据中。紧凑十六进制仅省去分隔符，仍需完整传送所有哈希。拒绝重复对象字段和非有限浮点数。
- 同作用域下保留至多一条已验证的密集哈希序列，全进程最多四条。针对默认数组、无空格数组和连续十六进制，按每 512 个哈希比较全部字节，含数组引号和分隔符。标准库解析剩余对象和变化部分。遇到不支持的排版、未匹配前缀或过期序列时回到普通解析。只复用已经核实的前缀内容。票据、租户、健康、时间、费用和布局仍逐次校验。
- 仅在所有分片完成且逐项验证组跨度对应的哈希后记录连续段。按模型、租户、副本、引擎代际、介质和原始组号隔离。查询要再次确认连续段身份、覆盖范围和最早过期时间。删除、改写、淘汰及 reset 都会使相应证明失效，窗口组仍核对活跃后缀。格式匹配本身不能证明 KV 驻留。
- 1.3 的额外空间以四条序列为上限，每条最多 16384 个哈希。三种字节表示合计每条约 3.11 MiB，不含 Python 字符串、集合和分配器开销。未增加常驻线程、独立数据库、GPU、CPU KV 池或存储写入层。GB10 仍只观测原生 NVMe。

独立验收需固定目标模型与工作负载，验证真实消费回执、工具提前量、冷热差异、TTFT、成本及异常恢复。GB10 仅比较已有引擎路径。
