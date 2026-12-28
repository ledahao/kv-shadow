# KV Shadow 1.3.11 安装与卸载

从发布包或项目根目录执行。安装和卸载均由部署者发起，不需要管理员权限。每个实例占用一个新的私有目录，默认是 `$HOME/.kv-shadow`。不同模型或租户使用不同目录。请使用运行该实例的同一个用户操作。

## 快速开始

发布包先用可信渠道提供的 SHA-256 核验。Linux 可以用以下命令，macOS 将第一行替换为 `shasum -a 256 -c kv-shadow-1.3.11.tar.gz.sha256`。

```sh
sha256sum -c kv-shadow-1.3.11.tar.gz.sha256
tar -xzf kv-shadow-1.3.11.tar.gz
cd kv-shadow-1.3.11
./kv-shadow install --dry-run
./install.sh
"$HOME/.kv-shadow/kv-shadow" doctor
```

默认仅安装程序并运行合成自检，不申请 GPU，不启动常驻服务，不接入生产。下面列出的安装方式是不同配置示例。在第一次安装前选定模式。再次安装相同版本和参数会校验已有文件并返回 `changed=false`。变更参数或升级时请使用新的独立目录，不会接管或覆盖旧目录。不要把新版本指向原有引擎、模型、spill 或旧的 KV Shadow 工作目录。

自 1.0.1 起使用固定的模块清单。归档必须包含所有列出的运行组件、手册、示例和完整的 `SHA256SUMS`。删除 NVMe 插件、篡改示例或重复校验条目都会导致安装预检失败。包内校验用于发现文件损坏，外部校验仍应在解压和执行脚本之前完成。

## GB10 只复用引擎原生 NVMe

DGX Spark 和其他 GB10 设备使用 `native_nvme_only`。此处的零内存预算指 KV Shadow 额外驻留的 KV 数据。引擎的活跃 KV、Session Pool、Prefill 工作区、原生 I/O 缓冲及观测进程仍需内存。保留原有四个长槽和原生落盘配置。安装、采样和卸载均不创建、修改、回收或预热原生缓存。引擎没有磁盘层时仅提供观测，容量不会自动增加。

- 在目标机执行时，默认检查设备树、DMI 和 `nvidia-smi` 返回的全部 GPU 名称。安装器也接受 `--hardware gb10`、环境变量 `KV_SHADOW_HARDWARE=gb10`、资产文件的 `hardware_profile` 或身份文件的 `hardware_profile`、`hardware`。任一来源命中即限制。设备隐藏或异地准备时显式指定 GB10。无法识别 GPU 的 Linux ARM64 节点标记为 `unknown_arm64`，同样只读。
- 预演检查 `config.kv_policy`，安装、`doctor` 和 `status` 检查顶层 `kv_policy`。要求 `native_nvme_only`、`cpu_mib=0`、`disk_mib=0`，安装后 `connector=null`。两项为 KV Shadow 额外预算，和引擎原有的容量分开。实例保留限制标记。运行时禁止本包的 RAM LRU、异步写回队列、第二写入器和主动预热。
- 禁用 `--manifest`、非零 `--cpu-mib`、非零 `--disk-mib`、`--vllm-python` 及 `--native required`，跳过可选编译。当前 vLLM 二级插件依赖 CPU 暂存，在 GB10 不生成挂载配置。已有引擎配置和老版本实例不因本包改变，不能把其他节点的 `kv-transfer.json` 移到 GB10 使用。

使用目标机上已有的 Rank 0 日志。可选参数 `--spill-file` 只对指定的同 Rank 原生文件读取文件系统元数据，路径由部署者确认。不要将 spill 文件传给 `--log`。

```sh
./install.sh --prefix "$HOME/kv-spark" --hardware gb10 \
  --log "$RANK_ZERO_LOG" --spill-file "$RANK_ZERO_SPILL" --dry-run
# 核对资源预算后以相同参数去掉 --dry-run 安装
"$HOME/kv-spark/kv-shadow" sample
cat "$HOME/kv-spark/run/cold.json"
```

`run/cold.json` 为独立的本地报告，不修改 Nexus v1。按最近 1 MiB 完整日志行做窗口统计，`Partial` 标明截取。相邻采样可能重叠，禁止累加。`generated` 为采样时刻，`log_modified` 为源文件最后修改时间，两者均为 Unix 秒，均不能确定单次恢复的时间或业务归属。日志与文件分开取证，不能凭设备型号、目录名或文件长度认定发生了磁盘命中。

| 字段 | 含义 |
| --- | --- |
| `file_state`、`logical_bytes`、`allocated_bytes` | 未指定、不可见或已观察的本地文件，逻辑长度与文件系统已分配的字节数 |
| `nvme_verified` | Linux sysfs 能确认直接挂载的 PCIe NVMe 时为 true，已知其他 NVMe 传输为 false，映射卷、容器不可见或缺少证据时为 null。无法单凭文件元数据证明引擎正在使用该文件 |
| `disk_evidence` | `none` 未见证据，`capacity_only` 仅见日志容量，`io` 见到写出或恢复。只有写出仍不能计为恢复 |
| `Cold` | `Spills` 写出次数、`Restores` 恢复次数、`Matched` 匹配成功请求的恢复次数、`Reused` 对应 Token、`P95` 恢复毫秒、`Errors` 校验异常。缺失的容量和耗时留空。估算节省时间独立于实测 TTFT |

## 采集与验证

vLLM 只读观测示例。端口须指向本机单模型实例，采集仅使用回环地址的 `GET /metrics`。

```sh
./install.sh --prefix "$HOME/kv-observe" --port 9021
"$HOME/kv-observe/kv-shadow" sample
"$HOME/kv-observe/kv-shadow" status
```

Spark 从 Rank 0 日志生成报告。将样例换成真实日志与经过核对的资产文件。已有采集器的实例请避免重复采集。外部日志、资产和身份文件由部署者保管，卸载不会修改它们。

```sh
./install.sh --prefix "$HOME/kv-spark" --hardware gb10 --log "$PWD/examples/synthetic.txt" \
  --asset "$PWD/examples/nexus-asset.example.json.in"
"$HOME/kv-spark/kv-shadow" sample
cat "$HOME/kv-spark/run/summary.md"
```

`--asset` 可选，输出 `run/feed.json`，格式为 `ardelva.kv.v1` 集群摘要。资产标识包括 cluster_id、group_id、replica_id、model_revision、hardware_profile。节点 v2 聚合仍由独立 fleet 采集器负责。此安装器不改写网关或上传报告。vLLM 的 `run/live-PORT.json` 为本地时间序列，不能直接作为该 v1 文件。

需要自动采样时，在安装命令上加入 `--systemd --interval 120`。仅适用有可用用户管理器的 Linux，间隔范围为 15–300 秒。每个目录有独立的 service 和 timer，单核上限 20%，内存上限 128 MiB。启动前检查冲突，失败时回滚。使用标准 `~/.config/systemd/user` 和用户级 timers.target，登录生命周期由系统管理。安装器不启用 linger。没有 systemd 时使用 `sample` 单次调用，由 Nexus 或其他调度器定时执行。

可在 `--port` 或 `--log` 模式添加 `--group-hour 36 --currency CNY`。36 为演示费率，按整个推理组每小时计价一次。vLLM 至少需要两次连续成功采样。对照实验与预取归因见[控制面手册](control.md)。

## 首选 Linux vLLM 原生缓存

无参数时使用 `observe`，沿用已有 GPU 前缀缓存和卸载配置。需要生成独显原生后端参数时，先复制并填写 `examples/kv-tier.json.in`。使用真实、不可变的租户、权重、布局、引擎构建、并行组、KV 精度、分词器、模板、哈希种子等标识。每个独立写入者另加实例 ID。TP 可配置，PP 和 DP 均为 1。使用已拥有且权限为 0700 的独立绝对目录，不能指向模型、旧缓存或应用安装目录。

```sh
./install.sh --prefix "$HOME/kv-native" --manifest /path/to/identity.json \
  --backend fs --cpu-mib 2048 --cache-root /path/to/private-nvme \
  --vllm-python /path/to/vllm/bin/python --dry-run
```

- 上例生成内置 fs 的预演计划。去掉 `--dry-run` 后安装工具并生成 `kv-transfer.json`。引擎所有者在隔离副本验证后自行指定唯一的 `--kv-transfer-config`。已有 PD、Mooncake 或其他连接器时先保留原配置，禁止直接叠加或替换。安装不预分配原生文件，也不修改推理参数。
- 仅用 CPU 时去掉 `--cache-root` 并改用 `--backend cpu`。直接存储需 `--backend gds --gds-verified`，保留 `--cache-root`，去掉 CPU 预算。此选项表示操作者已独立验证硬件、驱动、cuFile、文件系统与容器。GB10 禁止上述全部配置。
- 默认 `auto` 下，`--cache-root` 选择 fs，仅 `--cpu-mib` 和身份文件选择 CPU。新路径不接受 `--disk-mib`，需要由独立卷或项目配额限制磁盘。引擎在 `cache-root/generation` 下管理文件，卸载只移除本工具，不改动引擎数据。每个后端用独立目录，禁止复用原生 spill 或旧插件文件。
- `--cache-decode` 显式启用生成块卸载。只有模板保留上轮输出且哈希一致才可能复用。仅 fs 支持可选 `--agent-dir`，须同时提供 `--vllm-python` 并通过目标接口检查。详见[配置和例子](control.md)。其余原生模式可省略解释器离线生成配置，状态会标记尚未验证。探测只导入目标接口，无法确认真实设备能力或性能。
- CPU 预算是所有 worker 的合计值。安装前按 Linux 可用内存和可见 cgroup v2 有限父级余量取小值，申请超过一半或无法读取时退出。文件系统最低剩余空间为总量的 1/32，限制在 256 MiB 至 256 GiB。状态中的 `resources` 报告当前可用量和预算检查，不代表已分配量或系统硬限制。安装器和引擎的 cgroup 不同时必须在目标容器重新核验。

### 已有连接器与源代码镜像

`--vllm-python` 在隔离模式下探测目标解释器。若 vLLM 从受信源码树加载，可同时指定 `--vllm-root /work`，目录应直接包含 vllm/__init__.py。这个选项仅限原生后端，探测会执行该目录下的 Python 模块。镜像仍须能解析自身依赖。不能用同版本号的另一个 wheel 代替目标构建验证。预演不执行完整导入。

1.3.5 统一检查原生和旧版 arena 接口。先确认目标 Python 和来源可信。子进程使用隔离模式、关闭标准输入、隐藏 CUDA 设备，最多等待 90 秒。检查执行的是已有引擎的 Python 代码，不能将隔离参数当成运行不可信代码的沙箱。

- 安装时可给 `--vllm-python` 配套指定 `--vllm-sha256`，值为 vllm/v1/kv_offload 源码树的 64 位小写摘要。使用与[109 记录](control.md#109-引擎回读验证)相同的计算方法。只接受同一根目录的源码，限制 4096 个 Python 文件。不含 GPU 二进制、依赖包、权重或配置。该摘要不代替完整镜像身份。
- 指定解释器后，子进程须经独立管道返回最多 1024 字节的结构化结果，安装器核对接口与实际加载的源码。单独返回退出码 0、只打印日志、未加载插件、摘要不符或接口有变化均无法通过对应检查。vLLM 日志不会混入 Nexus 输出。旧版只检查子进程退出码，空操作程序可被误认成可用解释器。
- `status` 中的 `engine_check` 是安装时保存的 `kv-shadow.import.v1` 记录，包括 backend、source_files、source_sha256 和提示接口 api，未启用提示时 api 为空。未做导入校验时 engine_check 为空，vllm_import_checked 为 false。正式重复安装和 `doctor` 重新检查，变化时拒绝通过。预演、状态、采集和卸载不重新导入引擎。检查失败时仍可在排空后卸载，不改动外部 vLLM。
- `readback` 需要单独运行，只用于可丢弃的独显离线测试环境，要求明确提供预期源码摘要。它不会写入安装记录。安装、doctor 和监控均不会触发这项读写测试。GB10 和未识别的 ARM64 节点在创建测试目录和调用目标解释器之前拒绝执行。

已有单个本地 fs 或 KVShadow 写入层时，可对已有配置副本运行 [hint-config](control.md#已有写入层的配置副本)。该命令不分配存储，不导入用户插件，不修改安装实例或已有配置，须在目标解释器另验接口。不能为 GB10 创建提示配置。卸载前先从引擎侧解除引用并结束提示进程，运行期套接字和 layout.json 由创建者正常退出时清理。异常退出先确认进程身份和文件所有权，本工具不强制清掉外部目录。

## 兼容旧版固定槽插件（仅 Linux 独显）

沿用 `--disk-mib` 且不指定原生目录时选择旧版 `arena`，也可显式指定 `--backend arena`。此兼容路径依赖特定旧版 vLLM 私有接口，不声明兼容 0.35.0。

本包包含从单机 vLLM V1 现场版本抽离的 NVMe 二级存储和可选原生读库。安装程序将磁盘文件放在指定前缀之下，父目录应位于目标独占本地文件系统。要求支持文件锁、SQLite WAL、O_DIRECT、4 KiB 对齐和 posix_fallocate。先复制并填写 `examples/kv-tier.json.in`，用不可变身份值区分租户、模型权重、物理布局、引擎构建、并行方式、KV 格式、分词器和模板。其他影响缓存表示的参数也应加入身份文件。示例占位值不可用于业务。

```sh
./install.sh --prefix /data/kv-shadow-a --manifest /path/to/identity.json \
  --cpu-mib 2048 --disk-mib 32768 --vllm-python /path/to/vllm/bin/python --dry-run
```

以上为 2 GiB CPU 预算和 32 GiB 磁盘示例。去掉 `--dry-run` 才会预分配。CPU 预算是配置值，vLLM 加载时才实际分配。安装器核对可用内存及 cgroup 限额、磁盘余量，并保留磁盘容量 1/32 与 256 GiB 中较小者。CPU 申请超过当前可用内存一半时退出。真实容量还需结合模型启动后的余量确定。磁盘用量另计索引和日志。仅配置单机单副本，PP、DP 均为 1。模板中不同的 TP 数不代表已完成对应硬件验收。

安装时在私有暂存目录运行 32 个 4 KiB 块写入和回读自检。成功后生成 `kv-transfer.json`。可选的 `--vllm-python` 使用已有 Python 环境导入 vLLM 私有接口，检查时隐藏 GPU。缺少目标引擎时可先生成配置，此时 `vllm_import_checked=false`。本包不会安装、升级或卸载客户管理的 vLLM、PyTorch、CUDA 或驱动。导入校验不能代替目标镜像上的完整推理验证。

**接入由推理服务所有者单独执行。** 在目标引擎可读的 PYTHONPATH 加入安装前缀，将 `kv-transfer.json` 内容作为唯一一份 `--kv-transfer-config`。容器内须能以相同绝对路径读取代码、写入 cache 目录，并使用匹配的 UID 和 ABI。与其他连接器共存前须单独验证。不得共用同一 arena 写入者。引擎负责合法租户范围、cache_salt 以及模型版本变更后的重新隔离。KV 明文存放于本地，须使用受信主机和受保护存储。本包没有部署现场 scheduler 覆盖文件。先在独立副本完成恢复、输出正确性、性能和故障回退验收，再考虑切流。

## 依赖与断网安装

- 入口使用 POSIX sh 和常见系统文件工具。先检查 Python 3.11+、SQLite JSON、SSL、ctypes、文件锁。优先使用兼容的本机环境，也可显式给 `KV_SHADOW_PYTHON` 传入可执行路径。独立分析工具只依赖标准库，运行时隔离 PYTHONPATH 和用户 site-packages。
- 1.3.2 的解释器探测要求程序成功退出并返回预期标记。探测不读取请求管道，也不把探测消息混入命令的 JSON 输出。安装时选择的外部 Python 移走后，入口会依次尝试其他可用的本机解释器。`doctor` 和 `sample` 的子进程沿用本次检查通过的解释器，不改写安装清单。已安装的私有 Python 仍需通过原有完整性检查。
- 1.3.8 修复了相对 TMPDIR 在进入解包目录后指向错误位置的问题。下载、校验、解包和退出清理使用同一绝对路径，失败时保留用户提供的归档。断网预演仍需一个可用的本机解释器或校验通过的私有运行时。
- 无可用解释器时，通过 curl 或 wget 获取 Astral Python Build Standalone 3.12.13，先校验内置 SHA-256 再用 tar 解包。摘要按 uv 0.11.7 元数据固定。下载渠道为 releases.astral.sh 和 GitHub 官方发行页。支持 Linux glibc 与 macOS 的 x86_64、arm64。需要 sha256sum 或 shasum。临时目录和目标文件系统应允许执行。不会执行远程安装脚本或调用系统包管理器。
- 断网可设置 `KV_SHADOW_OFFLINE=1`。有合适 Python 时无需下载。也可给 `KV_SHADOW_RUNTIME_ARCHIVE` 设置对应平台的绝对归档路径，安装时强制使用此私有解释器。文件名为 `cpython-3.12.13+20260414-<target>-install_only_stripped.tar.gz`，target 取 `x86_64-unknown-linux-gnu`、`aarch64-unknown-linux-gnu`、`x86_64-apple-darwin` 或 `aarch64-apple-darwin`。归档也可按该名称放到解压包的启动脚本旁。校验失败终止安装。
- `--native` 只控制可选本地编译。默认 `--native auto` 仅在 Linux 的 arena 模式尝试使用 C++17、C11 编译器和 libcrypto.so.3 构建前缀索引与读取器。缺少可选依赖时自动使用 Python 实现，返回 native 数组列出实际构建项。可选 `--native off` 或 `--native required`，后者要求两项均成功。安装器不会接管系统编译工具链。原生校验以目标机器实际加载和存储自检为准。
- `--dry-run` 检查参数、资源和已有目录，不写入目标、不编译、不分配缓存、不启动服务。若系统缺少 Python，入口仍可能在临时目录准备解释器。严格断网环境请提前设置离线选项。

## 卸载与回退

**多实例保护。** 旧版本在自定义安装目录丢失 `.kv-shadow.json` 后，目录内的卸载脚本可能将默认实例当成目标。遇到这种情况请停止调用损坏的入口，保留目录并核对原清单与备份。1.3.4 的入口遇到缺失清单会拒绝运行。旧实例不会自动获得修复。部署者通过可信发行目录管理多个实例时，始终显式传一次 `--prefix`，预演后比对返回路径再调用正式命令。

先从引擎启动配置移除本实例的插件路径和连接器配置，等待原实例排空并释放 arena 锁。停止外部调度器及手动启动的进程。独立只读采集无需改动推理服务器。自带定时器由卸载器停用。运行以下命令前，另存所需历史报告。成功卸载会删除本实例的报告及旧版 arena 专用缓存、索引和日志。外部原生缓存、原生 spill 和部署方管理的目录均保留。按需停用 Agent 与路由进程，正常退出会释放自有套接字，外部路由目录的短期建议由该目录所有者管理。

```sh
./kv-shadow uninstall --dry-run
./uninstall.sh
# 自定义安装目录可直接使用该实例自带的命令
"$HOME/kv-observe/kv-shadow" uninstall
```

`./unstall.sh` 和 `./kv-shadow unstall` 是兼容别名。也可以从原始安装包运行 `./uninstall.sh --prefix /absolute/path`。无实例时重复卸载成功并返回 changed=false。

### 排空控制进程

安装后的 `control`、`benefit` 和 `hint-config` 持有安装目录的共享锁。1.3.4 将这项保护扩展至通过已安装入口启动的 `agent-sink` 与 `route`，覆盖等待回执及关闭子进程的时间。1.3.5 的独立 `readback` 同样持锁至子进程退出。卸载、别名和预演都要求独占同一目录。冲突时立即返回非零退出码和 `ok=false`，不停止定时器、不移除文件。此时仍可查询状态和执行采样。Nexus 应先停止产生新预测，收齐待处理反馈，再关闭输入管道，读完输出并等待进程退出。确认预演成功后再卸载。预演不会预留锁，正式卸载时会重新检查。

保护范围限于实现上述协议的本机进程，需要文件系统支持目录 flock。源码启动、旧版本、外部 Python 调用、引擎插件和其他程序需要部署者单独确认已排空。直接运行 Python 模块时不会取得安装目录锁。使用[本机写入与回退](control.md#本机写入与回退)中的前台命令可同时保护安装目录和通信目录。此机制不接管 Nexus 的会话存储，也不替业务方切换流量。

### 定时器启动失败后的清理

1.3.6 在启用失败时，仅清理本次成功创建且身份仍匹配的链接和空目录。安装器在等待用户级 systemd 返回后，会重新核验安装目录的独占锁、身份、清单和输出归属。此时出现了用户文件、目录被替换或仍有命令运行时，安装器会返回失败并保留现场。Nexus 不应把目录存在当成安装成功。

先保存并移走用户新增内容，核对托管文件，再执行卸载预演。若三个单元链接均已因回滚移除，卸载器须经用户管理器确认对应服务与定时器的 ActiveState 均为 inactive 才可继续。存在部分链接、同名外部单元链接、无法读到状态或仍在运行时停止清理。卸载不主动停止归属不明的单元。正常卸载仍须校验完整链接，停止后在移除链接前复核一次安装目录。相关回归使用临时目录和模拟的用户管理器。

### 保护报告和缓存

1.3.5 拒绝含重复字段、非有限数的安装清单和输出归属记录。文件损坏时采样和卸载会停止，先保留原目录并核对备份。

1.0.0 按输出文件名判断归属，可能覆盖或删除手动放入 `run/` 的同名报告。尚未部署时应使用 1.3.11，已有 1.0.0 实例请先将手工文件和需要留存的结果移出安装目录，使用对应版本自带命令管理。新版不会认领旧实例遗留的报告。

1.0.1 每次采集后原子更新 `.kv-shadow-outputs.json`，记录本实例生成的报告身份、时间戳、大小和 SHA-256。SQLite 采样库只记录文件身份、大小和时间戳，避免每次扫描全库。采集和卸载前会拒绝未经登记的同名文件、已编辑或被替换的报告，临时文件也不能冒充输出。请把需要保留的编辑稿移出该目录，再执行 `sample` 重建报告。回读期间不可修改或替换安装目录内容。突然中断导致记录未更新时，先备份并检查冲突文件。

1.3.11 在每份报告发布前和更新清单前复核采样开始时的清单文件身份和内容。采集期间替换清单，即使字节相同也会停止发布，保留替换文件。Nexus 的 `feed.json` 最后发布。各文件独立更新，若在发布中途发生冲突，已发布的文件和原地更新的 SQLite 数据库不会回滚。请保留现场并核对最后一次成功采样的备份。所有硬件类型均在读取日志前检查安装时记录的绝对路径，若被改为符号链接或不再指向常规文件则停止。正常日志轮转可以在原路径创建新常规文件。

1.3.10 对输出归属清单 `.kv-shadow-outputs.json` 只接受 `instance` 与 `files` 两个字段。实例身份、设备号、inode、大小和时间戳须为 JSON 整数。数据库以外的报告还要有 64 位小写十六进制 SHA-256。故障复现时，旧版采样会覆盖手工添加的备注，浮点数也可通过整数身份比较。现在遇到额外字段、错误类型或残缺记录时拒绝采样和卸载，保留原文件。部署方备注请放在实例目录之外。遇到错误先核对备份，勿自行生成清单认领报告。

1.3.9 在 `sample` 生成报告前核对安装文件清单。改动程序模块、原生扩展、解释器记录或 GB10 限制标记都会拒绝采样，保留现有报告和用户改动。常规采样检查私有 Python 根目录，跳过其内部文件，避免每轮读取完整运行时。完整校验使用 `doctor`。两者均不扫描 KV 数据区内容。这些检查用于发现文件漂移，入口、运行时和清单仍需由可信用户控制。卸载要求安装身份的设备号、inode 和 UID 都是 JSON 整数。

1.3.2 的 `sample` 使用实例自带命令。每轮先在 `run/.kv-poll-*` 中生成本轮报告，再核对目标文件身份、时间戳和内容，逐文件发布，最后更新 Nexus 的 `feed.json`。新文件通过同一文件系统的硬链接排他发布。采样中途出现的同名文件、被替换的数据库和外部编辑会阻止相应发布，失败路径不会按文件名补登记归属。vLLM 端点不可用时仍发布 `unavailable` 快照，命令返回失败，不沿用旧的计费窗口。

SQLite 库就地增量更新，不逐次复制或计算全库摘要。数据库游标可能在报告发布失败前已前进。多文件发布不保证整批原子性，调用方要同时核对退出码和结果时间。仅在支持硬链接的本地私有目录使用。请勿并发编辑运行目录，尤其不要在采样期间写入数据库、替换目录或修改临时文件。异常退出后残留物需先核对身份再处理。

仅旧版 arena 预建专有的索引和 I/O 日志，按设备号和 inode 验证身份。缓存的实际内容由引擎持续更新，不对整个缓存盘做摘要。写锁仍在使用或 SQLite 存在 WAL、SHM、回滚日志时，卸载及预演都会拒绝操作。先确认引擎已正常关闭并处理数据库恢复，不要强制删除这些文件。启用 systemd 的实例在卸载预演时也会核对所有单元链接。

1.3.8 只将符合本项目模块名、归属和源文件头信息的 CPython 字节码视为可清理缓存。对两个插件包内的 __pycache__，会拒绝多重硬链接、错误来源、非字节码内容和异常大小。时间戳型缓存须与源码修改时间和大小匹配，哈希型缓存要求当前解释器可验证其源码摘要。检查不加载字节码主体，无法保证主体没有被修改。遇到 unexpected bytecode file 时，先核对归属，将无法确认的内容备份并移到安装目录之外，再预演。

卸载器先核对目录身份、清单、文件摘要、外来文件、别名和活动写锁。只移除安装器管理的运行时、程序、配置、采集文件、缓存文件、专属定时单元以及自己创建且仍为空的单元目录。不会删除安装包、外部业务日志、原始模型、旧部署、系统 Python 或他人的定时器。主机 journal 由操作系统保留。磁盘删除为文件系统释放，不含介质擦除。发现外部文件、文件损坏、挂载冲突或仍有读写者时会拒绝清理，请先恢复清单或移走非托管内容。强制断电或 SIGKILL 等异常中止可能留下暂存目录，检查归属后单独处理。

## Nexus 自动化调用约定

1.3.4 要求使用完整长参数名。`--prefix`、`--hardware`、`--asset` 和 `--manifest` 不可重复。资产文件、身份清单、提示配置和控制面配置各限 256 KiB，拒绝重复 JSON 字段及非有限数。这样可避免同名硬件字段掩盖 GB10 限制。并行配置中的 tp、pp 和 dp 必须用整数。

1.3.5 对解释器路径、源码根目录和预期摘要同样拒绝重复参数。

1.3.7 将检查扩展至所有带值选项，覆盖端口、预算、后端、定价和目录等。即使值相同或混用两种写法，如 `--cpu-mib=512 --cpu-mib 0`，命令也会在执行前返回退出码 2 和 `invalid_arguments`。Nexus 应先合并默认值和用户配置，每个选项仅传一次。

可选前台命令 `agent-sink`、`route` 使用独立的 JSONL 状态流。它们通过已安装的可执行文件启动，无需设置 PYTHONPATH。V6 依赖与实际模型匹配的外部分词程序和词表，安装器不会下载模型资产。路径、词表摘要及模型名称由可信节点配置提供。具体参数、退出码和排空步骤见[本机写入与回退](control.md#本机写入与回退)。

节点代理以固定的可信用户直接执行 `kv-shadow`，参数用数组传递。只允许预先批准的安装父目录、日志来源、运行时和资源预算，不能接受外部用户指定任意解释器或 shell 代码。控制面先核对发布包 SHA-256，再运行 install --dry-run、install、doctor。按需安排 sample。撤销时运行 uninstall --dry-run 和 uninstall。既有实例的参数不同则拒绝覆盖。业务切流和 vLLM 挂载由独立的推理部署流程控制。

生命周期命令成功退出码为 0。标准输出为单行 JSON，含 ok、action 和 prefix，安装和卸载还含 changed。资源或运行错误返回非零和错误信息，参数解析错误使用退出码 2，标准输出为单行 `{"ok": false, "error": "invalid_arguments"}`，不回显参数值。代理要同时检查退出码与 JSON，超时或输出缺失按失败处理。不要把应用安装成功作为在线命中证明。Nexus 管理端按钮与实际生产发布不在此包中。

## 构建与复验

在源码仓库根目录使用 Python 3.11+ 执行以下命令。发布包只收录固定入口、运行时代码、样例和本手册，不包含本地实验数据、预编译二进制或凭证。

```sh
python3 -B -m unittest discover -s tests
python3 -B tools/package_release.py build
```

Linux 使用 `KV_TEST_NATIVE=required` 强制运行原生读写测试。定时器测试使用模拟的 systemctl，需在目标用户管理器上另做真实启动验收。
