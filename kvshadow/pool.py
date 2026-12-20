"""Explain dsgb10's minimum per-rank memory offer, in GiB."""

import re
from pathlib import Path

NUMBER = r"(\d+(?:\.\d+)?)"
HEADER = re.compile(
    rf"^session store: {NUMBER} GiB on every rank \(at most {NUMBER};"
    rf".*?ranks 0-(\d+): (.*?) GiB, less a margin of {NUMBER} and the Engram cache's {NUMBER}\)"
)


def parse_header(line):
    match = HEADER.search(line)
    if not match:
        raise ValueError("Unrecognized session store header")
    actual, cap, last, pairs, margin, cache = match.groups()
    values = re.findall(rf"{NUMBER}\s*/\s*{NUMBER}", pairs)
    if len(values) != int(last) + 1:
        raise ValueError("Missing memory offers")
    return dict(
        actual=float(actual),
        limit=float(cap),
        margin=float(margin),
        cache=float(cache),
        ranks=[[float(d), float(h)] for d, h in values],
    )


def budget(gib):
    return max(0, gib - max(0.25, gib / 16))


def offers(header, device_gain=0, pressure=0):
    for i, (device, host) in enumerate(header["ranks"]):
        d = device + device_gain - header["margin"] - pressure
        h = host - header["margin"] - header["cache"] - pressure
        yield dict(rank=i, device_net=round(d, 5), host_net=round(h, 5), offer=max(0, min(d, h)))


def ceiling(header, device_gain=0, pressure=0):
    return min(header["limit"], *(r["offer"] for r in offers(header, device_gain, pressure)))


# Supplement to patch 03 for this engine only. Main RoPE grows by the
# same eight lookahead rows previously allocated by the draft.
ROPE_BYTES = 1048576 * 32 * 8
LOCAL_PROJECTION_BYTES = 40 * (5120 * 2048 + (5120 // 32) * (2048 // 32))
STATIC_BYTES = ROPE_BYTES + LOCAL_PROJECTION_BYTES


ENGRAM_LOCAL_BYTES = 2 * (6400 * 6144 + 200 * 192)


def capacities(header, table, *, shared_static=False, local_engram=False):
    if local_engram and (not shared_static or header["cache"] != 4):
        raise ValueError("Patch 05 requires patch 04 and the 4 GiB Engram profile")
    extra = (STATIC_BYTES if shared_static else 0) + (ENGRAM_LOCAL_BYTES if local_engram else 0)
    lines = Path(table).read_text().splitlines()
    sizes = [tuple(map(int, line.split())) for line in lines[1:] if line.strip()]
    if (
        len(header["ranks"]) != 4
        or not sizes
        or any(len(r) != 6 or r[0] != 16 or r[2] != 32 or min(r) <= 0 for r in sizes)
    ):
        raise ValueError("Expected four ranks and six-column 16/32-row workspace data")
    baseline = next(r[5] for r in sizes if r[4] == 8192)
    for batch, used, _, _, chunk, _ in sizes:
        gain = (baseline - used + extra) / (1 << 30)
        cap = ceiling(header, gain)
        stressed = ceiling(header, gain, 0.5)
        candidate = dict(
            big_slots=4,
            chunk=chunk,
            index_rows=batch,
            saved_MiB=round(gain * 1024, 1),
            pool=round(cap, 3),
            budget=round(budget(cap), 3),
            budget_with_512MiB_pressure=round(budget(stressed), 3),
            pool_with_512MiB_pressure=round(stressed, 3),
        )
        # Keep full precision until after the LRU byte comparisons.
        yield candidate, cap, stressed


def diagnose(header, table=None, target=1.0):
    if not header:
        return {"status": "missing_header", "recommendation": "等待有效启动日志"}
    actual = header["actual"]
    projected = ceiling(header)
    observed_budget = budget(actual)
    ranks = list(offers(header))
    status = (
        "zero_pool"
        if not actual
        else "no_retention"
        if not observed_budget
        else "below_target"
        if actual < target
        else "ok"
    )
    for r in ranks:
        r["offer"] = round(r["offer"], 3)
        r["shortfall_GiB"] = {
            key: round(max(0, target - r[key]), 3) for key in ("device_net", "host_net")
        }
    report = dict(
        status=status,
        actual_GiB=actual,
        estimated_budget_GiB=round(observed_budget, 3),
        target_GiB=target,
        ranks=ranks,
        limit_GiB=header["limit"],
        margin_GiB=header["margin"],
        engram_GiB=header["cache"],
        zero_offer_ranks=[r["rank"] for r in ranks if not r["offer"]],
        predicted_GiB=round(projected, 3),
    )
    if abs(projected - actual) > 0.03:
        report["recommendation"] = "启动值与公式不符，先核对引擎版本与额外预留"
    elif header["limit"] < target:
        report["recommendation"] = "配置上限低于目标，先在隔离环境检查上限"
    elif actual >= target and observed_budget > 0:
        report["recommendation"] = "保留现有设置，跟踪快照和冷启动"
    elif any(r["host_net"] < target for r in ranks):
        report["recommendation"] = "主机内存余量不足，先检查共置服务和 Engram 预留"
    elif table and len(ranks) == 4 and header.get("compatible_workspace"):
        options = list(capacities(header, table))
        report["estimates"] = [o for o, _, _ in options]
        viable = [o for o, cap, _ in options if cap >= target and budget(cap) > 0]
        stable = [o for o, _, low in options if low >= target and budget(low) > 0]
        choice = max(stable or viable, key=lambda o: o["chunk"], default=None)
        report["candidate_rows"] = choice["chunk"] if choice else None
        report["pressure_ok"] = bool(stable)
        report["recommendation"] = (
            "仅在隔离机比较候选和基线"
            if stable
            else "候选仅在名义余量下达标，需隔离实测"
            if viable
            else "工作区候选均未达标，检查设备占用"
        )
    else:
        report["recommendation"] = "确认四长槽和 8192 行基线后再计算工作区收益"
    return report
