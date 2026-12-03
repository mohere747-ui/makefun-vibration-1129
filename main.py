"""Vibration trend classification and onset estimation, standard library only.

Each .in file in MAKEFUN_INPUT_DIR holds one JSON line with `timestamps` and
`values`; one JSON line with `label` and `onset_time` goes to the matching
.out file in MAKEFUN_OUTPUT_DIR.

The series is judged in log space.  An inactive floor is peeled off, robust
medians and Theil-Sen slopes find the departure, and the shape of the post-
departure group decides between the four change/no-change labels.  Three
guards handle the cases the brief calls out: a floor split must survive a
last-ten-readings check, a short spike must not be averaged out of the onset
search, and a very recent terminal tail is Rule C evidence.
"""

# v2 rewritten: floor guard, short-spike peak, Rule C wired.

import json
import math
import os


def med(a):
    """Median of a sequence; 0.0 when the sequence is empty."""
    s = sorted(a)
    n = len(s)
    if not n:
        return 0.0
    h = n // 2
    return s[h] if n % 2 else (s[h - 1] + s[h]) / 2.0


def active(times, values):
    """Return (time, log value) pairs above an estimated inactive floor.

    The floor sits in the widest gap between consecutive sorted log values,
    provided the two groups are far enough apart and the lower one really is
    low.  v2 fix 1: if fewer than five of the last ten raw readings survive
    that cut, the gap was a spike rather than a dormant floor, so the cut is
    discarded.  This keeps a fully recovered 3.5x spike in the active set.
    """
    logs = sorted(math.log(v) for v in values)
    cut = None
    for i in range(1, len(logs) - 1):
        gap = logs[i] - logs[i - 1]
        if gap < 0.3:
            continue
        if med(logs[:i]) - med(logs[i:]) > math.log(0.4):
            continue
        if cut is None or gap > cut[0]:
            cut = (gap, i)

    if cut is None:
        floor = -math.inf
    else:
        floor = math.exp(0.5 * (logs[cut[1] - 1] + logs[cut[1]]))
        # A large prefix/suffix split is a level shift, not an inactive floor:
        # peeling it would delete the pre-change baseline.  Only peel when the
        # low readings are scattered (true inactive periods) or a small prefix.
        below_t = [t for t, v in zip(times, values) if v < floor]
        above_t = [t for t, v in zip(times, values) if v >= floor]
        if below_t and above_t and max(below_t) < min(above_t) and len(below_t) >= 0.15 * len(values):
            above = sorted((t, math.log(v)) for t, v in zip(times, values) if v >= floor)
            third = max(1, len(above) // 3)
            up_trend = med([y for _, y in above[-third:]]) - med([y for _, y in above[:third]])
            below_med = med(logs[:cut[1]])
            early = med([y for _, y in above[:third]])
            # Peel only a true inactive floor: a much lower prefix that is
            # followed by a rising series.  A flat prefix/suffix split is a
            # level shift (keep the baseline); a similar-level prefix followed
            # by a gradual rise is the baseline itself (keep it too).
            if up_trend > 0.15 and below_med < early + math.log(0.5):
                pass
            else:
                floor = -math.inf
    if floor != -math.inf and sum(v >= floor for v in values[-10:]) < 5:
        floor = -math.inf
    return [(t, math.log(v)) for t, v in zip(times, values) if v >= floor]


def sen(xs, ys):
    """Sub-sampled Theil-Sen slope: median slope of time-separated pairs."""
    stride = max(1, len(xs) // 40)
    pairs = [(ys[j] - ys[i]) / (xs[j] - xs[i])
             for i in range(0, len(xs), stride)
             for j in range(i + stride, len(xs), stride)
             if xs[j] > xs[i]]
    return med(pairs) if pairs else 0.0


def grad_onset(t, y, j):
    """First point of a sustained climb, used for gradual rises."""
    n = len(y)
    span = max(1e-9, t[-1] - t[0])
    w = max(6, min(200, int(12 * n / span)))
    lo = max(6, j - min(80, j // 2))
    stride = max(1, (j - lo) // 80)
    cand = [(m, sen(t[m:min(n, m + w)], y[m:min(n, m + w)]))
            for m in range(lo, j, stride)]
    top = max((s for _, s in cand), default=0.0)
    for m, s in cand:
        if s > 0.30 * top and med(y[m:m + w]) > med(y[:m]) + 0.05:
            return m
    return j


def recent_tail(t, y, k):
    """Rule C: 2-5 readings, clearly elevated, in the last few days."""
    count = len(y) - k
    if k < 6 or count < 2 or count > 5:
        return False
    base = med(y[max(0, k - 20):k])
    if min(y[k:]) < base + 0.22:
        return False
    return t[-1] - 0.5 * (t[k - 1] + t[k]) < 7


def answer(label, onset):
    return {"label": label, "onset_time": onset}


def solve(times, values):
    act = active(times, values)
    if len(act) < 15 or act[-1][0] - act[0][0] < 14:
        return answer("insufficient_data", None)

    t = [p[0] for p in act]
    y = [p[1] for p in act]
    n = len(y)

    # v2 fix 3: judge Rule C on the FULL active series, glitches included,
    # before looking for an onset.  It only decides the case when no earlier
    # departure survives the confirmation gates below.
    tail_only = any(recent_tail(t, y, k) for k in range(max(6, n - 5), n - 1))

    stride = max(1, n // 2000)
    block = max(4, n // 8)
    overall = med(y[-block:]) - med(y[:block])
    base_thr = 0.10 if overall < 1.2 else 0.19

    onset_i = None
    for k in range(6, n - 1, stride):
        start = max(0, k - 20)
        while start and t[k - 1] - t[start] < 10:
            start = max(0, start - 10)
        if t[k - 1] - t[start] < 10:
            continue
        pre = y[start:k]
        pm = med(pre)
        if y[k] < pm + 0.04:
            continue
        steps = [abs(pre[i] - pre[i - 1]) for i in range(1, len(pre))]
        noise = max(0.5 * med(steps), 0.02) if steps else 0.025
        short = med(y[k:k + 6]) - pm
        if short < max(base_thr, 2.2 * noise):
            continue
        # v2 fix 2: compare the 15-reading window with the 6-reading one, so
        # a spike shorter than 15 readings is not averaged into the baseline.
        rise = max(med(y[k:k + 15]), med(y[k:k + 6])) - pm
        if rise < 0.18 or rise < 0.5 * short:
            continue
        onset_i = k
        break

    if onset_i is None:
        if tail_only:
            return answer("insufficient_data", None)
        early, late = med(y[:block]), med(y[-block:])
        if late - early > 0.22 and sen(t, y) > 0.00003:
            base = med(y[:min(10, n)])
            k = next((q for q in range(1, n) if y[q] > base + 0.05), 0)
            return answer("sustained_rise", round(t[k], 6))
        return answer("no_change", None)

    pre_span = t[onset_i - 1] - t[0]
    post = y[onset_i:]
    if onset_i < 6 or pre_span < 10:
        return answer("insufficient_data", None)
    if len(post) < 7 or t[-1] - t[onset_i] < 14:
        return answer("insufficient_data", None)

    pm = med(y[:onset_i])
    third = max(1, len(post) // 3)
    b1, b2, b3 = (med(post[:third]), med(post[third:2 * third]),
                  med(post[-third:]))
    # v2 fix 2 (shape): the first six post readings also feed the peak, so a
    # brief spike still registers even when the thirds dilute it.
    peak = max(med(post[:6]), b1, b2, b3)
    tail_slope = (sen(t[onset_i + third:], post[third:])
                  if len(post) > 2 * third + 2 else 0.0)
    onset = round(t[onset_i], 6)

    if peak - pm > 0.28 and b3 < peak - 0.15 and b3 < pm + 0.6 * (peak - pm):
        label = "spike_recovery"
    elif ((b3 > b2 + 0.07 and b2 > b1 + 0.05)
          or (b3 > b2 + 0.04 and tail_slope > 0.0015)):
        label = "sustained_rise"
        if overall < 1.2:
            onset = round(t[grad_onset(t, y, onset_i)], 6)
    elif med(post) - pm > 0.18:
        label = "step_stable"
        base = med(y[max(0, onset_i - 20):onset_i])
        for m in range(max(0, onset_i - 15), onset_i):
            if (y[m] > base + 0.08 and med(y[m:m + 4]) > base + 0.12
                    and min(y[m:onset_i]) > base + 0.04):
                onset = round(t[m], 6)
                break
    else:
        label = "no_change"
    return answer(label, onset)


def main():
    ind = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    outd = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(outd, exist_ok=True)
    for name in sorted(os.listdir(ind)):
        if not name.endswith(".in"):
            continue
        with open(os.path.join(ind, name), "r", encoding="utf-8") as fh:
            case = json.loads(fh.readline())
        result = solve(case["timestamps"], case["values"])
        with open(os.path.join(outd, name[:-3] + ".out"), "w", encoding="utf-8") as fh:
            fh.write(json.dumps(result, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
