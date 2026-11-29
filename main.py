"""Vibration trend classification and onset estimation (standard library only)."""
# v2: floor guard, short-spike peak, Rule C wired.
import json
import math
import os


def median(xs):
    s = sorted(xs)
    n = len(s)
    if not n:
        return 0.0
    return s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2])


def mad(xs):
    m = median(xs)
    return median([abs(x - m) for x in xs])


def active_values(times, values):
    """Split a low inactive floor off the observed amplitudes, on a log scale."""
    logs = sorted(math.log(v) for v in values)
    n = len(logs)
    best = None
    for i in range(1, n - 1):
        gap = logs[i] - logs[i - 1]
        if gap < 0.3:
            continue
        lo = median(logs[:i])
        hi = median(logs[i:])
        if lo - hi > math.log(0.4):
            continue
        if best is None or gap > best[0]:
            best = (gap, i)
    if best is None:
        floor = -math.inf
    else:
        floor = math.exp(0.5 * (logs[best[1] - 1] + logs[best[1]]))
    if sum(1 for v in values[-10:] if v >= floor) < 5:
        floor = -math.inf
    return [(t, math.log(v)) for t, v in zip(times, values) if v >= floor]


def slope(xs, ys):
    """Robust Theil-Sen slope from pairs that are well separated in time."""
    pairs = []
    n = len(xs)
    step = max(1, n // 40)
    for i in range(0, n, step):
        for j in range(i + step, n, step):
            if xs[j] > xs[i]:
                pairs.append((ys[j] - ys[i]) / (xs[j] - xs[i]))
    return median(pairs) if pairs else 0.0


def two_line_onset(t, y, j):
    """Fit a flat baseline plus a rising line; return the best breakpoint."""
    n = len(y)
    lo = max(6, j - min(40, j // 2))
    best = None
    for m in range(lo, j):
        base = median(y[:m])
        sl = slope(t[m:], y[m:])
        step1 = max(1, m // 200)
        step2 = max(1, (n - m) // 200)
        err = 0.0
        cnt = 0
        for i in range(0, m, step1):
            err += (y[i] - base) ** 2
            cnt += 1
        for i in range(m, n, step2):
            err += (y[i] - base - sl * (t[i] - t[m])) ** 2
            cnt += 1
        if cnt and (best is None or err / cnt < best[0]):
            best = (err / cnt, m)
    return best[1] if best else j


def slope_onset(t, y, j):
    """First point where a sustained upward slope appears, for gradual rises."""
    n = len(y)
    span = max(1e-9, t[-1] - t[0])
    w = max(6, min(200, int(12 * n / span)))
    lo = max(6, j - min(80, j // 2))
    step = max(1, (j - lo) // 80)
    cands = []
    for m in range(lo, j, step):
        stop = min(n, m + w)
        cands.append((m, slope(t[m:stop], y[m:stop])))
    top = max((s for _, s in cands), default=0.0)
    for m, s in cands:
        if s > 0.30 * top and median(y[m:m + w]) > median(y[:m]) + 0.05:
            return m
    return j


def terminal_departure(t, y, k):
    """Rule C: a short, clear upward departure at the very end of the series."""
    if k < 6 or len(y) - k < 2 or len(y) - k > 5:
        return False
    base = median(y[max(0, k - 20):k])
    tail = y[k:]
    if min(tail) < base + 0.22:
        return False
    return t[-1] - 0.5 * (t[k - 1] + t[k]) < 7


def solve(times, values):
    act = active_values(times, values)
    if len(act) < 15 or act[-1][0] - act[0][0] < 14:
        return {"label": "insufficient_data", "onset_time": None}
    t = [a[0] for a in act]
    y = [a[1] for a in act]
    n = len(y)

    # Rule C: a terminal upward tail, judged on the full active series (glitches included).
    term_c = False
    for kk in range(max(6, n - 5), n - 1):
        if terminal_departure(t, y, kk):
            term_c = True
            break

    j = None
    stepk = max(1, n // 2000)
    blk0 = max(4, n // 8)
    overall = median(y[-blk0:]) - median(y[:blk0])
    base_thr = 0.10 if overall < 1.2 else 0.19
    for k in range(6, n - 1, stepk):
        start = max(0, k - 20)
        while start > 0 and t[k - 1] - t[start] < 10:
            start = max(0, start - 10)
        if t[k - 1] - t[start] < 10:
            continue
        pre = y[start:k]
        pm = median(pre)
        if y[k] < pm + 0.04:
            continue
        diffs = [abs(pre[i] - pre[i - 1]) for i in range(1, len(pre))]
        noise = max(0.5 * median(diffs), 0.02) if diffs else 0.025
        short = median(y[k:k + 6]) - pm
        if short < max(base_thr, 2.2 * noise):
            continue
        long = max(median(y[k:k + 15]), median(y[k:k + 6])) - pm
        if long < 0.18 or long < 0.5 * short:
            continue
        j = k
        break

    if j is None:
        if term_c:
            return {"label": "insufficient_data", "onset_time": None}
        blk = max(4, n // 8)
        early, late = median(y[:blk]), median(y[-blk:])
        if late - early > 0.22 and slope(t, y) > 0.00003:
            base = median(y[:min(10, n)])
            k = next((q for q in range(1, n) if y[q] > base + 0.05), 0)
            return {"label": "sustained_rise", "onset_time": round(t[k], 6)}
        return {"label": "no_change", "onset_time": None}

    pre_count = j
    pre_span = t[j - 1] - t[0]
    post = y[j:]
    post_count = len(post)
    post_span = t[-1] - t[j]
    if post_count < 7 or post_span < 14:
        return {"label": "insufficient_data", "onset_time": None}
    if pre_count < 6 or pre_span < 10:
        return {"label": "insufficient_data", "onset_time": None}

    pm = median(y[:j])
    third = max(1, len(post) // 3)
    b1 = median(post[:third])
    b2 = median(post[third:2 * third])
    b3 = median(post[-third:])
    peak = max(median(post[:6]), b1, b2, b3)
    tail_slope = slope(t[j + third:], post[third:]) if len(post) > 2 * third + 2 else 0.0
    onset = round(t[j], 6)

    if peak - pm > 0.28 and b3 < peak - 0.15 and b3 < pm + 0.6 * (peak - pm):
        label = "spike_recovery"
    elif (b3 > b2 + 0.07 and b2 > b1 + 0.05) or (b3 > b2 + 0.04 and tail_slope > 0.0015):
        label = "sustained_rise"
        if overall < 1.2:
            onset = round(t[slope_onset(t, y, j)], 6)
    elif median(post) - pm > 0.18:
        label = "step_stable"
        base = median(y[max(0, j - 20):j])
        for m in range(max(0, j - 15), j):
            if (y[m] > base + 0.08 and median(y[m:m + 4]) > base + 0.12
                    and min(y[m:j]) > base + 0.04):
                onset = round(t[m], 6)
                break
    else:
        label = "no_change"
    return {"label": label, "onset_time": onset}


def main():
    ind = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    outd = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(outd, exist_ok=True)
    for name in sorted(os.listdir(ind)):
        if not name.endswith(".in"):
            continue
        with open(os.path.join(ind, name), "r", encoding="utf-8") as f:
            case = json.loads(f.readline())
        result = solve(case["timestamps"], case["values"])
        with open(os.path.join(outd, name[:-3] + ".out"), "w", encoding="utf-8") as f:
            f.write(json.dumps(result, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
