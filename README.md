# KV Shadow

KV Shadow 为私有化推理提供轻量控制面。vLLM 管理 KV 块、淘汰、读写与恢复。KV Shadow 依据原生事件维护有界的前缀索引，利用 Agent 等待工具的时间决定是否预取，向 Nexus 提供副本建议，并核对 TTFT、有效 Prefill 时间与每百万 Token 成本。

**[1.3 控制面、信任边界和验收](docs/control.md)** 介绍原生后端、Agent 提示、路由和真实成本证据。默认只观测。无需新建向量库、Redis、远端 KV 服务或 TCP 监听。命令通过标准输入消费可信事件，不会自动接管网关、启动推理或变更已有缓存。

1.3.8 保持标准 JSONL 和原有依赖。128K 混合组含 JSON 解析的首次决策在本机合成验收中九项各跑三轮，最高 P95 为 1.2601 ms。每次都读取完整报文，使用已有索引，清空查询缓存。未计入磁盘回读、路由文件写入和推理。可运行 `python3 -B -m bench.acceptance` 复测。见[测量口径](docs/control.md#128k-首次决策)和[27 轮明细](docs/validation/control-1.3.8.json)。

按引擎接口识别两种回读流程，支持混合组、滑窗和聚合块。已有本地写入层可用 `hint-config` 派生只读配置。109 同镜像原生文件回读已验证，插件仅在本地回放。见[现场差异](docs/control.md#引擎兼容性与现场差异)和[验证记录](docs/validation/native-109.json)。没有变更线上服务。

| 目标 | 推荐选择 |
|---|---|
| GB10 / DGX Spark | 引擎原有 NVMe，额外 CPU KV 为零，保留 Session Pool 和四个长槽 |
| 独显 Linux 的 vLLM | 已有 GPU 前缀缓存优先，按需生成原生 CPU、CPU + 文件系统或已核验的 GDS 配置 |
| Agent 和多副本 | 先运行 `control` 观测，独立验证后才启用 `--dispatch` 或 `--nexus-dir` |
| 采购、运维和收益核算 | 线上采样加整组费率，配对实验交给 `benefit`，缺失的证据留空 |
| 存量固定容量插件 | 显式 `arena` 或沿用原有磁盘参数，不会迁移引擎文件 |

**1.3.8 安装、卸载和 Nexus 非交互接口** 见 [安装手册](docs/install.md)。默认安装为当前用户的独立工具，自动检查 Python 和 SQLite。需要监控时选择端口或日志，可选启用用户级定时器。安装器不会修改推理进程，采集和卸载前会检查文件归属。已安装的控制命令未退出时会拒绝卸载。Nexus 建议目录支持[单写与回退](docs/control.md#本机写入与回退)，对照报告要求每一对请求的复用量一致才允许归因给预取。

1.3.8 增强[五组回读验收](docs/control.md#109-引擎回读验证)，要求前四组命中、第五组缺失，且引擎成功释放请求。V6 和路由进程在套接字丢失时报告失败。收益报告校验三组请求时间，拒绝与引擎证据矛盾的消费标记。修复相对临时目录清理，卸载前检查字节码缓存归属。未新增运行依赖，GB10 保持四个长槽和原生 NVMe。

1.3.7 的独立回读验收要求五组均有对应的原生加载回执，修复模拟引擎只确认一组也能通过的问题。控制面遇到损坏的失效事件会清空匹配依据并撤回建议。V6 拒绝分词程序提前返回的旧帧，成本报告检查消费区间和请求身份。安装入口拒绝重复传入带值参数。GB10 仍仅复用原生 NVMe，保留四个长槽。

1.3.6 使用同一前缀验证五组回读，拒绝跨组混用和无效块号。控制进程收到缓存失效事件后撤回相关 Nexus 建议，采样时按副本配对 TTFT 和 Prefill 计数。定时器启动失败后会复核安装目录，保护期间新增的用户文件。本地 128K 混合组含 JSON 解析的首次决策 [18 轮验收](docs/control.md#136-回归)最高 P95 为 1.6090 ms。新增回读断言只在模拟引擎上验证。

1.3.5 把[五组回读验收](docs/control.md#109-引擎回读验证)纳入发行包。独显环境可单独调用 `kv-shadow readback`，安装和监控均不自动执行。指定 vLLM 解释器后，安装器要求返回接口和源码摘要，`doctor` 复查是否变化。GB10 禁用该回读入口。修正单 Token 输出误计解码时间带来的虚假 Prefill 节省率，V6 在分词前过滤重复票据和错误模型。

1.3.4 修复自定义安装目录丢失清单后卸载命令可能指向默认实例的问题。新增两个可选的前台命令 `agent-sink` 和 `route`，方便 Nexus 单独管理。V6 收到终止信号后只接收已有票据的反馈，超时保留未结数量并返回失败。默认安装不会启动它们。见[本机写入与回退](docs/control.md#本机写入与回退)。

1.3.3 支持[重算、按需恢复和预取的三组对照](docs/control.md#三组对照)。在解压目录运行 `python3 -B examples/demo.py three-arm | ./kv-shadow benefit` 可用合成数据核对三种策略的 TTFT、同步 Prefill 时间和每百万 Token 净成本。缺少引擎回执时保留未知。源码中的 [TP8 离线复算](docs/v9.md#预取增量和两轮总耗时) 单列各分片提前完成的比例、写回等待和两轮总耗时。

1.3.2 在发布采样报告前重新核对文件归属，避免将运行中新增或改动的文件当成可卸载数据。vLLM 计数器按标签序列分别检查重置。多个引擎的成功数与输入、输出计数无法逐组核对时，保留观测值，省略费用。详见[采样窗口与计费](docs/control.md#采样窗口与计费)。

**GB10 只使用推理引擎原有的 NVMe 冷缓存。** 自动识别或指定 `--hardware gb10`。KV Shadow 只读观测，不另建 CPU KV 池、不主动预热到内存、不创建第二份缓存文件。没有原生磁盘层时仅提供监控。其他适配的 Linux 独显节点仍可显式选择 vLLM CPU + NVMe 分层。历史实验参数不适用于 GB10 新安装。

```sh
./install.sh
"$HOME/.kv-shadow/kv-shadow" doctor
# 需要移除时
./uninstall.sh
```

## 历史实验与专项能力

日志分析只读。元数据索引记录分片位置和状态，尚未实现跨引擎 KV Tensor 迁移。单机 NVMe 插件由现场版本抽离，在新环境中须独立验证引擎兼容性。历史实验结果只对应各自版本。

[P0 第五版实测与部署记录](docs/p0-v5.md)涵盖 8 卡 128K 元数据回放、四长槽候选、统一采集和后台实验调度。

[历史现场核验与独立实验](docs/field-p0.md)记录了实际内存和 NVMe 分配、vLLM 来源计数及 CPU 提前回读对照。生产没有已验证的提前预取收益。

[独立 CPU / NVMe 分层缓存与 vLLM V1 连接器](docs/tier.md)包括 Agent 提前预取、两台机器的真实 KV 对照实验和逐组计时。

[107 / 109 GPU 流式对照](docs/gpu-stream.md)说明两轮 Prefill 成本口径、首 Token 验收和后台资源保护。

## 四层评价

报告以 **有效 Prefill 成本节省率** 和 **每百万有效 Token 推理成本** 为核心。L1 解释缓存命中，L2 比较配对实验的同步成本，L3 检查延迟与吞吐，L4 按整组时间与成功产出核算成本。费用和真实性能缺少证据时留空。

- [指标、计费与质量约束](docs/evaluation.md)
- [集群与节点两级监控](docs/fleet-monitor.md)
- [Ardelva Nexus 只读采集与导出](docs/nexus.md)
- [当前实验数据和分长度回放](docs/results.md)
- [四长槽优化与 32K、64K、128K 隔离 A/B](docs/long-ab.md)

## 轻量部署

推荐用 [P0 定时采样](docs/p0.md) 生成会话池诊断、重复 Prefill 成本和隔离 A/B 对照报告。仅运行标准库脚本，运行间隙不保留 Python 进程。元数据索引和 GPU 实验按需独立启用。

```bash
python3 -m kvshadow.p0 --log examples/synthetic.txt --table examples/workspace.txt --out run/demo
cat run/demo/summary.md
python3 -m json.tool run/demo/nexus.json
```

[开源项目与架构取舍](docs/open-source.md) · [四长槽回放与采样开销](docs/results.md) · [报告字段和后台运行](docs/p0.md)

## 三分钟复现

从仓库根目录运行，使用 Python 3.11 或更高版本。以下两条命令只依赖标准库，无需 GPU、模型或生产日志。

```bash
python3 -m kvshadow.shadow examples/synthetic.txt
python3 -m kvshadow.capacity examples/synthetic.txt --history examples/history.txt
```

第一条命令在 `run/report.json` 写入统计。示例共 3 条请求，2 条冷启动。第二条比较 7 档工作区。512 行方案的估算池容量是 1.077 GiB，每个 Rank 预留临时空间后，持久驻留预算约 0.827 GiB。示例使用合成请求，容量输入保留了实验的四节点内存条件。

## 从现象到实验

| 路径 | 回答的问题 | 入口 |
| --- | --- | --- |
| R1 请求分析 | 有公共前缀时，为何仍然从头计算？ | [shadow.py](kvshadow/shadow.py) |
| R2 元数据索引 | 同一个块的所有分片是否都在？ | [catalog.py](kvshadow/catalog.py) · [vLLM 事件](kvshadow/vllm_events.py) |
| R3 容量回放 | 四个 1M 槽位保持不变时，能给快照腾出多少空间？ | [capacity.py](kvshadow/capacity.py) · [引擎补丁](patches/) |
| GPU 实验 | 缩小批次后 Top-K 是否一致？完整推理的首字延迟如何变化？ | [RTX 算子](bench/index/) · [GB10 四节点](bench/fleet/) |

## 结果速览

一次四节点启动中，两台设备的 CUDA 空闲内存低于 2 GiB 安全余量。引擎按最小可用额度分配，所有 Rank 的会话池都变成了 0。活跃会话仍能复用，但该运行周期的采样中没有请求留下窗口快照。

保留 16 个槽位，其中 4 个支持 1,048,576 个位置。源码容量模型估算，复用临时缓冲区并将索引批次改为 16 行后，2,048 行和 512 行 Prefill 分别可腾出 1,787 和 2,075 MiB。另加静态表共享后，1,024 行候选的池容量估算为 1.628 GiB，额外占用 512 MiB 后约为 1.128 GiB。**完整引擎 A/B 尚无实测结论**。减小分块可能增加长请求首字延迟。

- [实验记录及估算边界](docs/results.md)
- [采样、事件协议与扩展方式](docs/architecture.md)
- [引擎补丁、构建和隔离 A/B](docs/experiments.md)

## 仓库范围

代码由集群实验脚本整理而来。设备清单、工作目录、测试二进制和运行参数由部署方提供。样例不包含业务文本、真实会话标识、认证信息或模型文件。引擎补丁和 CUDA 基准依赖独立取得的 dsgb10 源码。发布范围和第三方源码的再分发权尚待仓库所有者确认。

参阅 [Agent 冷缓存与 NVMe 收益监控](docs/cold.md)。

[KV Shadow V2 实现、六项 P0 边界与资源测量](docs/v2.md)

[128K 匹配、TP8 分片与 Nexus 路由实验](docs/v3.md)记录热索引 P95、适用边界和 GPU 队列。
