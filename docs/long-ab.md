# 四长槽 Session Pool 与长上下文实验

本实验使用四台 GB10 和真实 dsgb10 推理进程。输入为固定种子生成的合成 Token。没有生产请求镜像、生产模型端口调用或在线切流。运行条件与结果见[实验记录](results.md)。

## 1. 保持槽位和余量

所有阶段保留 16 个槽位，其中 4 个为 1,048,576，12 个为 131,072。每个 Rank 保留 2 GiB 安全余量和主机侧 4 GiB Engram 额度。池由最小可用额度限制。引擎在初始化推测解码图后执行一次 `state_reserve`。此时没有可用额度，后续请求就没有持久快照池。运行中释放的内存不会自动进入池。

在 01 至 03 的候选基础上，单独应用 [04](../patches/long/04-share-static.patch)。基准源码版本及前置步骤见[构建手册](experiments.md)。以下命令仅用于独立副本，构建目录不能与基准共用。

```bash
git -C "$ENGINE" apply --check "$PWD/patches/long/04-share-static.patch"
git -C "$ENGINE" apply "$PWD/patches/long/04-share-static.patch"
cmake -S "$ENGINE/engine" -B "$ENGINE/build-long"
cmake --build "$ENGINE/build-long" --target dsgb10_rank -j1
python3 -m kvshadow.capacity examples/synthetic.txt --history examples/history.txt --shared-static
```

- 主模型普通 RoPE 多分配 8 个前瞻位置，DSpark 借用该表且不再释放它。YaRN 维持独立。按 1M 上下文、每位置 32 个 float2，净减少 256 MiB。该估算需要启用 DSpark。
- 40 层的 `wo_b` 及其 FP8 缩放原本各保留四份分片。本 Rank 已有的那份直接供 Prefill 使用。其余三份按 Rank 顺序紧凑存储，结果仍在原偏移按原顺序相加。净减少 `40 × (5120 × 2048 + 160 × 64)` 字节，即 400.391 MiB。
- 初始化阶段复用约 40.04 MiB 的四分片暂存区。沿用原有集合通信，在同一流中复制远端部分，同步后释放。新增设备复制可能影响冷启动。收益按稳态分配字节估算，不包含分配器取整、CUDA 图变化、其他进程变化或潜在主机收益。

## 2. 区分池容量和分块效应

| 组别 | 二进制 | Prefill 行数 | 池上限 GiB / Rank | 用途 |
|---|---|---:|---:|---|
| `control` | 原版 | 8,192 | 12 | 同窗口默认策略对照，记录实分配池 |
| `zero1024` | 01–04 | 1,024 | 0 | 强制零池对照 |
| `shared1024` | 01–04 | 1,024 | 1 | 与零池组同二进制、同分块 |
| `shared2048` | 01–04 | 2,048 | 1 | 与上一组同池容量比较分块代价 |

选择 1 GiB 上限是为了让两组有池候选具备相同的 0.75 GiB 跨请求预算。每组都禁用实验磁盘层和停机保留。此设计测量可用池的作用，不能证明现网共置条件下一定能分到 1 GiB，也不能隔离补丁 04 自身的速度变化。空闲对照可能已分到非零池。

每组重启独立的四 Rank 测试进程，只通过实验 Unix Socket 串行执行。输入依次为 32,768、65,536、131,072 Token。每档三轮，每轮依次发送基础请求、带基础会话的分叉请求、同分叉输入的独立冷请求。每次最多贪心生成 8 个 Token。128K 档含生成余量，需要长槽。每轮结束释放三个实验会话。四组共 108 次真实推理调用。

种子固定为 623。分叉精确改写最后 1,024 个 Token，超出活跃环形窗口。每档可复用前缀上限为 31,744、64,512、130,048。必须比对完成日志中的请求序号、实验会话、输入长度、复用长度、输出长度与停止原因。基础请求和冷请求复用数必须为零。两个有池候选都必须分到 1 GiB，且每档三次分叉均有基础快照和 `snapshot` 恢复证据。只看到 `live`、`end`、计划恢复或池非零都不能通过。输出 ID 或结束原因不一致会中止。失败时保留实验日志供排查。

## 3. 空闲运行与退出

1. 先按[短测步骤](experiments.md)部署独立短测。为长测使用新的同路径私有工作目录。四台分别放入 `bench/fleet/*.py` 文件、`kvshadow/` 包、独立的 `control` 与 `candidate`、实验专用的 `test-fleet.conf` 和 `fleet.toml`。使用 [示例配置](../bench/fleet/fleet.example.toml) 的长测选项。设置 `short_workdir` 指向 Rank 0 短测目录。配置各二进制和 fleet 文件的 SHA-256。保留所有权重和 Engram 分片的只读输入路径，禁止复用生产输出目录。
2. 每台在对应的目录中执行 `python3 -B node.py 0 check`，按本机替换 Rank。导入引擎测试客户端的源码目录仅在 Rank 0 必需。Rank 0 通过 SSH 访问其他三台。可用 `python3 -m unittest discover -s tests -v` 在仓库内离线验证。
3. 在 Rank 0 私有工作目录中运行下方命令。每次运行使用全新的实验目录。后台方式为临时 systemd 服务，主机重启后需要重新检查现场。

```bash
systemd-run --user --unit=kv-long-ab-v3 --working-directory="$PWD" \
  --setenv=KV_RUN_FLEET=1 --setenv=KV_RUN_LONG=1 \
  -p Nice=15 -p IOSchedulingClass=idle -p KillMode=mixed -p NoNewPrivileges=yes \
  -p UMask=0077 -p TimeoutStopSec=25s /usr/bin/python3 -B "$PWD/coord.py"
cat gate.json
```

协调器每分钟读取短测状态，短测完成且结果校验通过后，重新累计 600 秒全组空闲时间。主机名、业务监听端口、引导端口、GPU 计算进程、引擎进程、至少 111 GiB 主机可用内存均须满足条件。每组启动前再次检查，实验文件锁和二进制摘要必须通过。运行中每秒轮询业务端口、其他 Rank 进程及外来 GPU 进程。控制连接断开或检查异常时，节点仅终止自己启动的实验子进程。单组上限 2,100 秒，客户端套接字超时 240 秒。轮询存在间隙，仍需遵守集群资源调度。不得为了测试停止业务。

撤销仅停止长测协调器 `systemctl --user stop kv-long-ab-v3.service`。系统级部署去掉 `--user` 并使用相应管理权限。检查四台实验进程均已退出，保留原始结果。不要按进程名称批量终止引擎。

## 4. 结果边界

- `gate.json` 显示短测前置状态、空闲观察时间或当前请求。只有 `complete` 才可引用结果。`stopped` 时检查日志，避免再次读取半轮测量。
- `trials.json` 仅本机保留，含原始输出 ID、每个 Rank 的启动内存和逐请求时间。`summary.json` 按输入长度汇总。`arms` 以原版为对照，`pool_only` 以强制零池为对照。分开看基础、分叉、独立冷请求的 TTFT 和 TPOT。
- [四层评价](evaluation.md)按各档实际输入长度计算。有效 Prefill 成本节省率比较九次串行请求的客户端总时间减去解码时间。每百万有效 Token 的成本取整组小时费率，未配置时只报告整组小时。每档只有三轮，固定顺序存在热身和温度偏差。禁止外推到并发业务或据此自动上线。
- `nexus.json` 使用独立的 `kv-shadow.long-ab.v1`，每档四条原版对照记录和一条强制零池对照记录。按 `protocol`、`generated_utc`、`prompt_tokens`、`variant`、`baseline` 区分。只写本地聚合，不向 Nexus 或 GitHub 发送实验数据。
