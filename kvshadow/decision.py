"""Shadow only. Times are calibrated for one engine, rank count and prefix bucket."""
import math


def choose(total, matched, queue_ms, ms_per_token, *, wait_ms, read_ms, install_ms,
           probability, overhead_ms, miss_penalty_ms, min_gain_ms=2):
    values = (queue_ms, ms_per_token, wait_ms, read_ms, install_ms,
              probability, overhead_ms, miss_penalty_ms, min_gain_ms)
    if (type(total) is not int or type(matched) is not int or not 0 <= matched < total <= 131073
            or not all(type(v) in (int,float) and 0 <= v <= 600000 and math.isfinite(v)
                       for v in values) or probability > 1 or ms_per_token == 0):
        raise ValueError("invalid prefetch calibration")
    cold = queue_ms + total * ms_per_token
    # Only disk->RAM can overlap the tool and queue. Installation is on the critical path.
    hit = max(queue_ms, read_ms - wait_ms) + install_ms + (total-matched)*ms_per_token
    expected = probability*hit + (1-probability)*(cold+miss_penalty_ms)
    gain = cold - expected - overhead_ms
    use = matched > 0 and gain > min_gain_ms
    # p * (cold - hit + miss) must strictly exceed all fixed costs plus miss.
    span = cold - hit + miss_penalty_ms
    hurdle = overhead_ms + miss_penalty_ms + min_gain_ms
    threshold = hurdle / span if matched and span > hurdle else None
    return dict(action="prefetch" if use else "recompute",
                recompute_ms=cold, prefetch_expected_ms=expected if matched else None,
                probability_must_exceed=threshold,
                exposed_read_ms=max(0, read_ms - wait_ms - queue_ms) if matched else None,
                selected_cost_ms=expected + overhead_ms if use else cold,
                net_gain_ms=gain if matched else None, selected_ms=expected if use else cold)
