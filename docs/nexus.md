# Ardelva Nexus 只读接入

KV Shadow 定时生成 `kv-shadow.metrics.v1`，独立长测通过后提供 `kv-shadow.long-ab.v1`。新增 [导出器](../kvshadow/nexus.py) 将两份数据投影为 `ardelva.kv.v1`，为 Ardelva Nexus 的管理员视图提供单组只读数据。[网关接收端](https://github.com/ledahao/aitoken-gateway/commit/e1dea3661c43a5cf6a996dd2f15c7f2229000be2)已合入 main。未部署接收端时，文件只留在 Rank 0。

### 网关版本

[网关补丁](../integrations/nexus/aitoken-gateway.patch)对应 `ledahao/aitoken-gateway` 基准 `22bcbd6e49fbd4d1c3db2077f7fa86fe7d59a4d0`。仅在干净的网关开发副本应用一次。已有 `e1dea36` 或更新版本的副本无需再次应用。

```bash
PATCH="$PWD/integrations/nexus/aitoken-gateway.patch"
git -C "$NEXUS_SRC" apply --check "$PATCH"
git -C "$NEXUS_SRC" apply "$PATCH"
(cd "$NEXUS_SRC" && go test ./...)
```

应用后参阅网关 `docs/kv-shadow.md`。跨机环境使用独立只读采集身份与固定导出文件，部署方需要核实目标网关、绑定和传输路径。导出器单独运行时不会向外发送任何数据。

### 快速验证

```bash
python3 -m kvshadow.p0 --log examples/synthetic.txt --table examples/workspace.txt --out run/demo
python3 -m kvshadow.nexus --asset examples/nexus-asset.example.json.in \
  --source run/demo/nexus.json --out run/export/feed.json
```

正式环境复制[资产模板](../examples/nexus-asset.example.json.in)到私有目录，填写唯一五元组。可选 `group_hour` 和三位大写 `currency`，仅在源端未提供价格且有整组小时数据时补算。每 120 秒执行第二条命令，按需加 `--long /path/to/long-test`。只投影允许字段，不输出原始请求、日志、会话标识或 Token ID。上游文件限制 256 KiB，输出为权限 0600 的原子替换文件。读入或校验失败时保留上一份。Nexus 依据源文件时间判定过期，重复导出不会刷新计时。

仅在 Dashboard 展示进程配置 `ARDELVA_KV_FEED` 为受控本地镜像的绝对路径，`ARDELVA_KV_BINDING` 为五个标识按下述顺序用斜线拼接。每次只显示当前版本。仅管理端 GET `/admin/control` 读取，无新增业务端口。生产行没有配对节省率。长测 15 条记录按基线区分，不可加总。费率、资产登记与网关窗口关联仍须在实际控制面核实。未实现实时 SLO 联合判定。

新版增加[四 Rank 两级监控](fleet-monitor.md)。下方旧版补丁仅覆盖 v1，部署 v2 时使用最新网关 main。

## 1. 只读接入

```mermaid
flowchart LR
    R[Rank 0 本地日志] --> K[KV Shadow 定时采样]
    B[隔离 A/B 结果] --> K
    K --> F[本地 nexus.json]
    F -.只读.-> A[Nexus 采集适配器]
    I[资产及整组费率] --> A
    G[网关质量与请求统计] --> A
    A --> D[成本与服务质量视图]
    D --> E[隔离实验建议]
```

建议由部署侧适配器每 2 到 3 分钟读取一次。每个推理组只采 Rank 0，独立 RTX 主机只采实验状态。用部署清单绑定 `cluster_id / group_id / replica_id / model_revision / hardware_profile`，避免将四个 Rank 重复计价。GB10、RTX、vLLM 各自使用独立数据源。对 vLLM 后续可映射原生缓存计数和网关指标，dsgb10 专用池容量不适用时留空。

采集器仅需读取聚合文件。默认文件权限为创建者私有，可用同用户隔离进程读取或经专门的只读导出目录交接。不得挂载模型、原始日志、数据库或实验目录。若未来采用集中推送，由适配器负责认证、加密传输和有界重试。服务故障时丢弃过期快照，不回压推理。

## 2. 版本化数据契约

| 字段 | 用途 |
| --- | --- |
| `schema`、`generated_utc` | 版本和 UTC 生成时间，格式为 YYYY-MM-DD HH:MM:SS |
| `log_state`、`pool_gib` | 日志可用性及每 Rank 池容量，零与未知分开显示 |
| `gates.fleet`、`gates.index` | 实验状态与源更新时间 `updated_unix`，独立于文件生成时间 |
| `records[].scope`、`variant` | `engine_log / observed` 为生产采样，`serial_fleet_ab` 为实验，含 control、compact2048、compact512 |
| `L1` | 输入、复用、请求总量及两种命中率 |
| `L2` | 实测配对节省率、估算潜力、按输入长度统计。后两者仅供排查 |
| `L3` | 延迟、吞吐、成功请求数量及结束原因。字段随数据源变化 |
| `L4` | 有效 Token、整组小时、计费范围、成本、币种和缺失原因 |

完整规则见[口径说明](evaluation.md)。阅读样例可运行以下命令。无需生产数据。

```bash
python3 -m kvshadow.p0 --log examples/synthetic.txt --table examples/workspace.txt --out run/demo
python3 -m json.tool run/demo/nexus.json
```

接收端仅接受已知版本及字段。遇到 `null` 或字段缺失显示待采集，禁止补零。生产快照按资产、范围、变体和生成时间去重。实验按资产、变体及 `gates.fleet.updated_unix` 去重，同一实验在后续报告出现时只更新展示。建议超过三个采样周期无新快照时显示过期。RTX 只有索引结果时 `records` 为空，不能推算整机收益。

## 3. Nexus 视图与验收

- **成本视图**按推理组列出整组小时、有效输入和输出、每百万 Token 成本和费率来源。没有组价时用整组小时作为待定价用量。窗口间存在重叠，禁止把相邻快照累加。跨组须对齐相同时间、币种和模型后以总成本除以总有效量。月度结算需要无重叠明细，当前快照只用于观测。
- **性能视图**分开显示生产与实验，区分引擎 Prefill 和客户端 TTFT。由 Nexus 关联同一时间段的网关成功率、尾延迟和服务质量目标。按输入长度选择下一组实验。缺失网关数据时标记服务质量未验证。
- **优化视图**优先显示通过输出一致性验证的配对节省率和成本变化，同时展示样本量、冷请求退化和实验条件。仅在能解释同一负载、SLO 达标且结果可复现时生成变更建议。首版保持只读。
- **验收顺序**先以合成输入验证字段、计费、负收益和空值，再对一组脱敏快照验证去重与离线重传，最后在不转发业务请求的条件下与 Nexus 资产库做一对一核对。撤销时关闭适配器即可，无需重启推理服务。

## 4. 长测协议扩展

[长上下文实验](long-ab.md)使用单独的 `kv-shadow.long-ab.v1` 本地聚合文件。接收端应先检查同轮 `gate.json` 为 `complete`，按资产、协议、生成时间、输入长度、实验组和基线去重。`shared1024` 有原版与强制零池两条比较记录，禁止加总请求数、时间或金额。仅支持原 `kv-shadow.metrics.v1` 的接收端应跳过这个文件。

## 5. 管理接口

管理员登录后读取 `GET /admin/control`，由 Dashboard 在原控制响应中加入 `kvShadow.State`。只有 `current` 时读取 `kvShadow.Feed.Asset`、`Generated`、`Gates` 和 `Rows`。该接口不接收写入。观测行的 `Variant` 为 `observed`，`Pool` 单位为 GiB，`Hit` 和 `Saving` 为百分数，`Price` 是每百万有效 Token 成本。空值不参与统计。未配置时无此字段。过期或资产不匹配时只返回状态。

在 Rank 0 使用 Linux ARM64 网关测试程序运行 `TestKVAdminFeed`，可在独立会话下原地验证真实导出、未登录拦截、管理员接口与所需页面资源。此测试使用独立控制套接字，不能替代生产管理页面验收。
