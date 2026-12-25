"""Build bounded, offline P0 reports without opening any inference endpoint."""

import argparse
import json
import math
import os
import re
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from .comparison import compare
from .cost import prefill_cost
from .metrics import observed, window
from .pool import diagnose
from .reporting import nexus_snapshot, overview
from .shadow import connect, ingest


def collect(log, out, table=None, target=1.0, step=1024, rate=None, currency=None, meter=False):
    db = connect(out / "shadow.db")
    try:
        db.execute("pragma cache_size=-1024")
        db.execute("pragma temp_store=FILE")
        with db:
            epoch, _ = ingest(db, log, max_bytes=8 << 20)
            db.execute("delete from events where rowid <= (select max(rowid)-100000 from events)")
            db.execute("delete from startup where epoch not in (select epoch from cursor)")
            offset = db.execute("select off from cursor where epoch=?", (epoch,)).fetchone()[0]
            backlog = max(0, log.stat().st_size - offset)
            usage = (
                window(db, epoch, backlog == 0, rate, currency) if meter else dict(state="disabled")
            )
        costs = prefill_cost(db, epoch, step, rate)
        header = db.execute("select header from startup where epoch=?", (epoch,)).fetchone()
        return dict(
            backlog_bytes=backlog,
            metrics=observed(costs, usage),
            pool=diagnose(json.loads(header[0]) if header else None, table, target),
            costs=costs,
        )
    finally:
        db.close()


def markdown(data):
    lines = ["# KV Shadow · P0", "", data["utc"] + " UTC", ""]
    lines.extend(overview(data))
    if "pool" in data:
        d = data["pool"]
        lines += ["## Session Pool", "", f"{d['status']} · {d['recommendation']}", ""]
        if "ranks" in d:
            lines += [
                f"实测 {d['actual_GiB']} GiB / Rank，估算驻留预算 {d['estimated_budget_GiB']} GiB。",
                "",
                "| Rank | CUDA 净余量 GiB | 主机净余量 GiB | 可提供 GiB |",
                "|---|---:|---:|---:|",
            ]
            lines.extend(
                f"| {r['rank']} | {r['device_net']} | {r['host_net']} | {r['offer']} |"
                for r in d["ranks"]
            )
        if d.get("estimates"):
            lines += [
                "",
                f"目标 {d['target_GiB']} GiB，建议隔离验证的 Prefill 行数为 {d['candidate_rows'] or '无'}。",
                "",
                "| 候选 Prefill 行数 | 估算池 GiB | 额外压力 512 MiB 时 GiB |",
                "|---:|---:|---:|",
            ]
            lines.extend(
                f"| {r['chunk']} | {r['pool']} | {r['pool_with_512MiB_pressure']} |"
                for r in d["estimates"]
            )
        c = data["costs"]
        lines += [
            "",
            "## 重复 Prefill",
            "",
            f"当前周期最近 {c['requests']} 条，待读 {data['backlog_bytes']} 字节。",
            f"输入 {c['prompt_tokens']}，复用 {c['reused_tokens']}，未复用 {c['computed_tokens']} Token。",
            f"完全冷启动 {c['cold_requests']} 条，结束时有快照 {c['snapshots_nonzero']} 条。",
            f"记录的 Prefill 合计 {c['total_prefill_ms']} ms，其中完全冷启动 {c['cold_prefill_ms']} ms。",
            f"匹配后重算 {c['matched_recomputed_tokens']} Token，按长度分摊约 {c['estimated_repeat_ms']} ms。",
            f"公共前缀未知 {c['unknown_prefix_requests']} 条。按 {c['step']} 对齐，{c['candidate_requests']} 条最多可再复用 {c['candidate_tokens']} Token。",
            f"候选分摊 {c['estimated_candidate_ms']} ms。时间按请求内未复用 Token 线性分摊，未扣除恢复开销，不代表实测收益。",
            "",
        ]
        if c["group_cost_per_hour"] is not None:
            lines += [
                f"整组每小时费率 {c['group_cost_per_hour']}，候选成本估算 {c['estimated_candidate_cost']}（同币种）。",
                "",
            ]
        lines += [
            "### 离线快照间隔比较",
            "",
            "| 间隔 | 候选请求 | 候选 Token | 分摊 ms | 按每块 8 个快照推算的最大行数 |",
            "|---:|---:|---:|---:|---:|",
        ]
        for step, row in c["sweep"].items():
            lines.append(
                f"| {step} | {row['requests']} | {row['tokens']} | {row['estimated_ms']} | {row['max_chunk']} |"
            )
        lines += ["", "按完成请求独立估算，未模拟驻留或驱逐。各行互斥，不能相加。", ""]
    if "log_error" in data:
        lines += ["日志不可用或格式异常，暂停成本估算。", ""]
    for kind in ("fleet", "index"):
        if kind not in data:
            continue
        ab = data[kind]
        lines += [f"## {kind} A/B · {ab['state']}", ""]
        if ab["state"] != "complete":
            continue
        if kind == "fleet":
            lines += [
                "| 版本 | 池 GiB | 分叉复用 Token 合计 | 分叉 TTFT 中位 ms | 对基线变化 | 冷 TTFT 中位 ms |",
                "|---|---:|---:|---:|---:|---:|",
            ]
            for tag, row in ab["values"].items():
                g = row["groups"]
                f = g["fork"]
                lines.append(
                    f"| {tag} | {row['pool_GiB']} | {f['cached_tokens']} | {f['ttft_ms']['median']} | {f['ttft_delta_pct']}% | {g['cold']['ttft_ms']['median']} |"
                )
            lines += ["", "每组仅 3 条分叉请求。生成一致但分叉复用为零时，不能确认缓存生效。", ""]
        else:
            lines += [
                "| 上下文 | 128 行均值 ms | 16 行变化 | 32 行变化 | 基线首尾漂移 |",
                "|---:|---:|---:|---:|---:|",
            ]
            for ctx, r in ab["values"].items():
                lines.append(
                    f"| {ctx} | {r['baseline_ms']} | {r['delta16_pct']}% | {r['delta32_pct']}% | {r['baseline_drift_pct']}% |"
                )
            lines += ["", "负值表示用时减少。仅统计索引算子，未测端到端吞吐。", ""]
    return "\n".join(lines) + "\n"


def publish(out, name, text):
    tmp = out / (name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(out / name)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--log", type=Path)
    p.add_argument("--table", type=Path, help="Only use with matching four-rank 8192-row baseline")
    p.add_argument("--target", type=float, default=1.0)
    p.add_argument("--step", type=int, default=1024)
    p.add_argument("--group-hour", type=float, help="Cost per hour for the whole inference group")
    p.add_argument(
        "--meter",
        action="store_true",
        help="Track consecutive live polls. Never use for historical files",
    )
    p.add_argument("--currency", help="Optional ISO-style currency label for the group rate")
    p.add_argument("--fleet", type=Path)
    p.add_argument("--index", type=Path)
    p.add_argument("--out", type=Path, default=Path("run/p0"))
    p.add_argument("--state-dir", type=Path, help="keep incremental SQLite state outside reports")
    a = p.parse_args()
    if a.meter and not a.log:
        p.error("--meter requires --log")
    if a.currency and (not re.fullmatch("[A-Z]{3}", a.currency) or a.group_hour is None):
        p.error("Use --currency with three uppercase letters and --group-hour")
    if not any([a.log, a.fleet, a.index]):
        p.error("Provide --log, --fleet or --index")
    if (
        not math.isfinite(a.target)
        or a.target <= 0
        or a.step < 1
        or (a.group_hour is not None and (not math.isfinite(a.group_hour) or a.group_hour < 0))
    ):
        p.error("Invalid target, step or hourly rate")
    os.umask(0o077)
    a.out.mkdir(parents=True, exist_ok=True)
    data = {"utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")}
    if a.log:
        try:
            data.update(
                collect(a.log, a.state_dir or a.out, a.table, a.target, a.step,
                        a.group_hour, a.currency, a.meter)
            )
        except (OSError, ValueError, sqlite3.Error, StopIteration) as exc:
            data["log_error"] = type(exc).__name__
    for kind, path in (("fleet", a.fleet), ("index", a.index)):
        if path:
            data[kind] = compare(path, kind, a.group_hour, a.currency)
    publish(
        a.out,
        "nexus.json",
        json.dumps(nexus_snapshot(data), ensure_ascii=False, indent=2, allow_nan=False) + "\n",
    )
    publish(a.out, "summary.md", markdown(data))
    publish(a.out, "summary.json", json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    if "log_error" in data:
        raise SystemExit("P0 input error: " + data["log_error"])


if __name__ == "__main__":
    main()
