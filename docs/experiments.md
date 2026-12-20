# 隔离实验手册

基准源码为 dsgb10 `db1df8fadb82d0805fe0a0879d0990da84a380eb`。需要有权使用的独立源码副本、CUDA 13 工具链及其构建依赖。`ENGINE` 指向含 `engine/` 和 `fleet/` 的源码根目录。下文命令从本仓库根目录执行。生产目录不能作为实验工作目录。

## 容量表与补丁

仓库已带容量表。若要重新生成，先使用未应用补丁的基准源码。生成器从特定版本的 C++ 分配表达式提取数据，升级引擎后需要重新核对行号、布局及常量。

```bash
REPO="$PWD"
mkdir -p run
(
  cd "$ENGINE" || exit 1
  python3 "$REPO/tools/generate_sizes.py"
  g++ -std=c++17 -Iengine -I/usr/local/cuda/include calc.cpp -o calc
  ./calc > "$REPO/run/workspace.txt"
)
python3 -m kvshadow.capacity examples/synthetic.txt --history examples/history.txt --table run/workspace.txt
```

在干净的候选副本应用补丁。先保留基准二进制，使用相同的工具链和权重构建候选。

```bash
git -C "$ENGINE" apply --check "$PWD"/patches/*.patch
git -C "$ENGINE" apply "$PWD"/patches/*.patch
cmake -S "$ENGINE/engine" -B "$ENGINE/build-candidate"
cmake --build "$ENGINE/build-candidate" --target dsgb10_rank -j1
```

| 补丁 | 作用 | 默认行为 |
| --- | --- | --- |
| 01 | 保留最多 4 个对齐的快照位置，零预算时记录提示 | 未设置 `DSGB10_KV_ANCHORS` 时沿用原保留规则 |
| 02 | 用 `SPARK_KV_MIN_POOL_MIB` 编译宏拒绝池容量过小的实验实例 | 未定义时关闭。对照实验需要观察零池，保持关闭 |
| 03 | 合并注意力、索引、MoE、Engram 临时工作区，缩小索引批次 | `KV_INDEX_ROWS` 默认为 16，也可编译为 32 或 128 |

补丁 03 依赖相同计算流上的顺序和通信流回到主流前的 `rs_join`。Q 在索引阶段仍然存活，因此放在独立偏移。索引分数和注意力输出复用 Q 后面的区间。持久 Top-K、残差与 Engram 主机双缓冲保持分离。更改调度或增加多流重叠时需要重新核查生命周期。

## RTX 独立算子

使用支持 SM120a 的 RTX 主机，在独立目录构建。只使用引擎的索引相关文件。

```bash
mkdir -p run/index
nvcc -std=c++20 -gencode arch=compute_120a,code=sm_120a --expt-relaxed-constexpr -O3 \
  -I"$ENGINE/engine" bench/index/bench.cu "$ENGINE/engine/kernels/prefill_index.cu" \
  "$ENGINE/engine/attn/indexer.cu" -o run/index/bench
(
  cd run/index || exit 1
  KV_RUN_GPU=1 python3 ../../bench/index/watch.py
)
```

监控只考虑 GPU 0、1。每 30 秒采样，要求连续 300 秒利用率为零、已用显存低于 512 MiB、剩余超过 8,192 MiB 且无计算进程。符合条件后在单卡上按 32K、128K、1M 运行真实索引算子，每组使用同一随机种子，比较 128、16、32、128 四轮结果。`state.json` 记录状态，`result.txt` 仅在全部通过后写出。`equal=1` 表示位置和分数逐字节相同。耗时是三次 CUDA Event 计时的均值。

## GB10 四节点完整引擎

只在独立实验集群或已分配的空闲窗口运行。使用新的私有目录。四台本地磁盘的绝对路径必须一致。空闲检测有轮询间隙，不能替代调度器的独占分配。

1. 在四台主机的工作目录放入 `bench/fleet/` 下的 Python 文件。复制 `fleet.example.toml` 为 `fleet.toml`，按真实主机名、SSH 别名、绝对路径、业务端口和两个二进制的 SHA-256 填写。不要提交本地配置。
2. 放入可执行的 `control` 和 `candidate`，以及独立的引擎 fleet 文件。分别对应原版和候选二进制。四台须能访问各自的权重与 Engram 分片。Rank 0 还需能够从源码目录导入 `engine/server/tests/serve_test.py`。
3. 在各节点工作目录运行 `python3 node.py 0 check`，将 0 替换为本机 Rank。确认 Rank 0 到其他节点的非交互 SSH 可用。使用 Python 3.11+，不要启用优化模式。
4. 在 Rank 0 的工作目录执行 `KV_RUN_FLEET=1 python3 coord.py`。后台部署可使用独立 systemd 服务托管该命令。结果保留在该目录，按轮次归档。

协调器每分钟检查一次，连续 10 分钟满足条件才运行。各节点要求主机名一致、没有计算进程或引擎进程、业务和引导端口空闲、MemAvailable 至少 111 GiB。测试使用独立 Unix Socket，三组均关闭磁盘层和停机保留，单组最多 210 秒。控制脚本断开或发现其他计算任务时，节点只退出自身启动的实验进程。

对照组使用原版 8,192 行，候选使用 2,048 和 512 行。三组保持 16 个槽位和 4 个长槽。每组用合成 Token 执行三轮基础请求、尾部改写分叉和独立冷请求，每次最多生成 8 个 Token。`gate.json` 是状态，`trials.json` 是每组累积数据。需确认状态为 `complete` 后再引用结果。若状态为 `stopped`，保留现场并检查日志和 Token 差异。没有自动上线步骤。

## 汇总

由[只读 P0 报告](p0.md)分别读取实验目录。定时器可以在等待空闲期间运行，状态文件会显示是否具备实际数据。三个 GB10 版本会同时改变工作区布局、索引批次和 Prefill 行数。原版与压缩版的差异属于组合效果，仅两个压缩版间直接比较分块差异。空闲窗口下的设备余量可能比业务部署大，需同时记录对照组的池大小。对照组有快照时不能据此声称复现了线上零池。

## 四层评价所需的实验记录

新版协调器从同目录引入 `measure.py`。合成输入和分组顺序保持不变，新增每次调用的单调时钟耗时、队列时间、协议版本和结束原因。结果日志中输出 ID 仅用于本地比对。对照结果写入 `summary.json` 和 `nexus.json`，细节见[指标定义](evaluation.md)。

短测固定输入为 10,864 个 Token。新增[独立长测协议](long-ab.md)在短测完成并通过校验后，重新等待四台空闲。独立候选另加 `patches/long/04-share-static.patch`。四组分别运行 32K、64K、128K，合计 108 次请求。长测结果由协调器按长度独立汇总，不能用短测的 `--fleet` 解析。
