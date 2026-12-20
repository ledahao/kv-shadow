"""Present aggregates locally. No endpoint, credentials or outbound network calls."""


def nexus_snapshot(data):
    """Only project approved aggregate fields. Never copy unknown raw metadata."""
    export = dict(
        schema="kv-shadow.metrics.v1",
        generated_utc=data["utc"],
        records=[],
        gates={},
        log_state="unavailable" if "log_error" in data else "not_configured",
    )
    if "metrics" in data:
        export["log_state"] = "backlog" if data["backlog_bytes"] else "current"
        export["pool_gib"] = data["pool"].get("actual_GiB")
        export["records"].append(dict(variant="observed", **data["metrics"]))
    for k in ("fleet", "index"):
        if k not in data:
            continue
        ab = data[k]
        export["gates"][k] = dict(state=ab["state"], updated_unix=ab.get("at"))
        if k == "fleet" and ab["state"] == "complete":
            for name in ("control", "compact2048", "compact512"):
                arm = ab["values"][name]
                export["records"].append(
                    dict(variant=name, pool_gib=arm["pool_GiB"], **arm["metrics"])
                )
    return export


def display(x, unit=""):
    return "—" if x is None else f"{x:.4f}{unit}"


def overview(data):
    lines = []
    if "metrics" in data:
        m = data["metrics"]
        cache, work, service, money = (m[k] for k in ("L1", "L2", "L3", "L4"))
        first = service["engine_prefill_ms"] or {}
        tpot = service["active_tpot_ms"] or {}
        currency = money.get("currency") or ""
        lines += [
            "## 核心指标与四层评价",
            "",
            "| 层级 | 指标 | 结果 |",
            "|---|---|---|",
            f"| L1 缓存 | Token 命中率 / 请求命中率 | {display(cache['token_hit_pct'], '%')} / {display(cache['request_hit_pct'], '%')} |",
            "| L2 计算 | **有效 Prefill 成本节省率** | 线上流量未配对，见独立 A/B |",
            f"| L2 计算 | 候选时间占比（估算） | {display(work['estimated_opportunity_pct'], '%')} |",
            f"| L3 服务 | 引擎 Prefill P50 / P95（ms） | {display(first.get('median'))} / {display(first.get('p95'))} |",
            f"| L3 服务 | 活跃 TPOT P50 / P95（ms） | {display(tpot.get('median'))} / {display(tpot.get('p95'))} |",
            f"| L3 服务 | 窗口有效吞吐 / 输出吞吐（Token/s） | {display(service['effective_tokens_per_second'])} / {display(service['output_tokens_per_second'])} |",
            f"| L4 成本 | **每百万有效 Token 推理成本** | {display(money.get('cost_per_million_tokens'), currency)} · {money.get('status', money['state'])} |",
            f"| L4 成本 | 每百万有效 Token 整组小时 | {display(money.get('group_hours_per_million_tokens'))} |",
            "",
            f"当前日志样本中 {service['successful_requests']} 条正常完成，生成 {service['successful_output_tokens']} Token。引擎 Prefill 不含前端排队，无法代表客户端 TTFT。",
            "",
        ]
        if money["state"] == "observed":
            lines += [
                f"独立计费窗口覆盖最近 {money['elapsed_s']:.1f} 秒，成功输入 {money['successful_input_tokens']}、输出 {money['successful_output_tokens']} Token。保留空闲时间，零产出时不计算单价。",
                "",
            ]
        if work["by_input_length"]:
            lines += [
                "### 按输入长度分组的离线估算",
                "",
                "| 输入 Token | 请求数 | Token 命中率 | 可能再复用 Token | 候选时间 ms | 占全部候选时间 |",
                "|---|---:|---:|---:|---:|---:|",
            ]
            for key, label in [
                ("lt8k", "<8K"),
                ("8k_32k", "8K 至 <32K"),
                ("32k_128k", "32K 至 <128K"),
                ("ge128k", "≥128K"),
            ]:
                b = work["by_input_length"].get(key)
                if b:
                    lines.append(
                        f"| {label} | {b['requests']} | {display(b['token_hit_pct'], '%')} | {b['candidate_tokens']} | {b['estimated_ms']} | {display(b['estimated_share_pct'], '%')} |"
                    )
            lines += [
                "",
                "分组包含有完成行的请求。占比用于选择后续验证负载，不能当作实测节省率。",
                "",
            ]
    if data.get("fleet", {}).get("state") == "complete":
        lines += [
            "## 隔离推理组对照",
            "",
            "| 版本 | Token 命中率 | 有效 Prefill 成本节省率 | TTFT P50 ms | TPOT P50 ms | 有效 Token/s | 整组小时/百万 | 成本/百万 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for tag, arm in data["fleet"]["values"].items():
            m = arm["metrics"]
            l3 = m["L3"]
            spend = m["L4"]
            lines.append(
                "| "
                + " | ".join(
                    [
                        tag,
                        display(m["L1"]["token_hit_pct"], "%"),
                        display(m["L2"]["effective_prefill_saving_pct"], "%"),
                        display(l3["client_ttft_ms"]["median"]),
                        display((l3["tpot_ms"] or {}).get("median")),
                        display(l3["effective_tokens_per_second"]),
                        display(spend["group_hours_per_million_tokens"]),
                        display(spend["cost_per_million_tokens"], spend["currency"] or ""),
                    ]
                )
                + " |"
            )
        lines += [
            "",
            "仅统计相同串行负载的请求窗口。有效 Prefill 为全程减去引擎解码，含同步缓存和调度开销。样本不足以判断线上 SLO。破折号代表缺少数据。",
            "",
        ]
    return lines
