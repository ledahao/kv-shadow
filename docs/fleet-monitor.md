# Ardelva Nexus 两级监控

## 数据路径

Rank 0 的 `ardelva.kv.v1` 保持原样。新任务每 120 秒在四台各执行一次低优先级 Python 脚本，本地读取操作系统计数器、驱动和当前引擎日志，生成独立的 `ardelva.kv.v2` 文件。四台本地脚本退出后只保留计数器基线。没有新监听端口、不读取对话内容、不请求推理、不启动 CUDA 上下文。Rank 0 通过已有 SSH 信任关系触发其余三台，节点名与 Rank 分别核对。每台只传递白名单指标。单台不可达、超时或时钟偏差超过 60 秒时对应行标为 missing。

- `rows` 沿用单个推理组的请求、成本、复用和实验数据，不按节点倍增。保留上游生成时间，重新采节点不会刷新集群时间。
- `nodes` 严格按 0 至 3 排列。进程存在不代表服务可用，需结合网关健康检查。启动 CUDA 和当前系统内存分列。Offer 按各 Rank 启动时设备余量、主机余量、引擎安全预留和池上限计算，不能用于在线扩容。
- GPU 以 `nvidia-smi` 为准。GB10 不提供当前空闲显存时留空。零池可确定池内快照驻留为零，活跃槽的 KV 不在此列。非零池不推断单卡持久占用，Rank 0 只提供最近完成请求时模型记录的 store MiB。
- 每次读启动日志前 32 KiB，Rank 0 额外读取末尾 64 KiB，仅读取聚合字段。全机 NVMe、Rank 进程读和 RDMA 收发按相邻采样差值换算 MiB/s。首次采样、设备变化、重启、计数回退或间隔超过 360 秒留空。进程读包括其他文件，无法从中分离 Engram。RDMA 计数包括其他业务。

## 部署

为四台创建路径相同的私有目录并复制 `kvshadow/node.py` 为该目录的 `node.py`。Rank 0 同时复制整个 `kvshadow` 包，按[配置样例](../examples/fleet-nexus.json.in)创建本地 `local.json`。填写主机名、已验证的 SSH 别名、展示标签、当前日志路径和与旧数据源完全相同的资产五元组。配置和运行文件不要提交。使用能读取本机引擎进程状态的普通账号。

```sh
umask 077
python3 -B -m kvshadow.fleet_feed --config local.json \
  --source ../nexus-v1/run/feed.json --out run/feed.json
systemd-run --user --unit=kv-nexus-fleet --working-directory="$PWD" \
  --on-active=15s --on-unit-active=120s --timer-property=AccuracySec=4s \
  -p Type=oneshot -p Nice=19 -p IOSchedulingClass=idle -p CPUQuota=10% \
  -p MemoryMax=96M -p NoNewPrivileges=yes -p TimeoutStartSec=30s \
  /usr/bin/python3 -B -m kvshadow.fleet_feed --config local.json \
  --source ../nexus-v1/run/feed.json --out run/feed.json
```

生产环境可用系统级临时定时器指定普通账号并限制只可写采集目录。临时定时器不跨主机重启。每台采集使用 nice 19、空闲 I/O。Rank 0 限额仅适用于本地任务，不覆盖其他三台。SSH 超时 12 秒，单次驱动查询超时 4 秒。旧 v1 任务保持独立。

## 面板与验收

使用[新版网关](https://github.com/ledahao/aitoken-gateway/blob/main/docs/kv-shadow.md)。先升级展示进程并确认原 v1 面板可用，再把受限镜像输入指向独立的 v2 文件，维持原资产绑定。无需修改推理核心或模型配置。管理员 `GET /admin/control` 里的 `kvShadow.Feed.Rows` 是集群表，`kvShadow.Feed.Nodes` 是节点表。至少等待两轮采样。核对四行、端口数量、时间、缺失值和零池提示。回退时切回原 v1 文件，停止 `kv-nexus-fleet.timer` 即可。请勿将 v2 推给只支持 v1 的旧面板。
