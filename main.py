#!/usr/bin/env python3
"""Vibration trend classification and onset estimation.

Reads one JSON line {"timestamps": [...], "values": [...]} from a .in file
in MAKEFUN_INPUT_DIR and writes {"label": ..., "onset_time": ...} to the
matching .out file in MAKEFUN_OUTPUT_DIR. Python 3.13 standard library only.

Method (log space throughout, amplitudes are multiplicative):
  1. Split off low inactive floor readings: every distinct-value threshold
     is scored by the gap above it and the separation of the two clusters;
     the widest validated gap wins. A split is validated when the low group
     is interleaved with active readings, or very low, or the active level
     returns to the same value on both sides of the low block.
  2. Drop isolated single-reading glitches for shape analysis (they still
     count as active readings for rules A/B).
  3. Rules A/B: <15 active readings or active span <14 days -> insufficient.
  4. Robust time-binned median levels. A spike is an elevated episode that
     rises to a peak and recovers toward baseline; recurring similar episodes
     are normal operating levels. Otherwise detect abrupt jumps and linear
     trends; classify step / rise by whether the post-onset level keeps
     climbing or settles on a plateau.
  5. Rule C: a clear upward departure only at the very end with 2-5
     elevated readings inside 7 days -> insufficient_data.
  6. Onset = first persistent crossing of a fraction of the change,
     refined on raw readings near the detected change; reported as the
     midpoint bracketing it.
"""
import json
import math
import os

LABELS = ("sustained_rise", "step_stable", "spike_recovery",
          "no_change", "insufficient_data")


def med(xs):
    xs = sorted(xs)
    n = len(xs)
    if n == 0:
        return 0.0
    return xs[n // 2] if n % 2 else 0.5 * (xs[n // 2 - 1] + xs[n // 2])


def mad(xs, centre=None):
    if not xs:
        return 0.0
    c = med(xs) if centre is None else centre
    return med([abs(x - c) for x in xs])


# ---------------------------------------------------------------- active set

def _floor_split(ts, vs, idx):
    """Widest validated low split among idx, or None.

    Candidate thresholds are the distinct values. A threshold passes when
    the gap above it is >= 1.35x, the log-mean separation of the two sides
    is >= ln(2.5), and the low side is interleaved with active readings,
    or very low (< 5% of the high median), or the active level returns to
    the same value on both sides of the low block.
    """
    sv = sorted(vs[i] for i in idx)
    logs = [math.log(v) for v in sv]
    n = len(sv)
    if n < 4:
        return None
    # Prefix sums of log values for O(1) cluster means.
    pref = [0.0]
    for x in logs:
        pref.append(pref[-1] + x)
    # Cheap O(1) pass: collect thresholds with a big gap and separation.
    # Only those few get the O(n) validation below.
    cands = []
    k = 2
    while k <= n - 2:
        j = k
        while j < n and sv[j] == sv[k]:
            j += 1
        if j >= n:
            break
        lo_max, hi_min = sv[k - 1], sv[j]
        gap = hi_min / lo_max if lo_max > 0 else 0.0
        if gap >= 1.35:
            m0 = pref[j] / j
            m1 = (pref[n] - pref[j]) / (n - j)
            if m1 - m0 >= math.log(2.5):
                cands.append((gap, m1 - m0, hi_min, lo_max))
        k = j
    best = None  # (gap_ratio, separation, threshold)
    for gap, sep, hi_min, lo_max in cands:
        low = [i for i in idx if vs[i] < hi_min]
        high = [i for i in idx if vs[i] >= hi_min]
        low_med = med([vs[i] for i in low])
        high_med = med([vs[i] for i in high])
        tlo0 = min(ts[i] for i in low)
        tlo1 = max(ts[i] for i in low)
        thi0 = min(ts[i] for i in high)
        thi1 = max(ts[i] for i in high)
        overlap = min(tlo1, thi1) - max(tlo0, thi0)
        span_lo = tlo1 - tlo0
        interleaved = span_lo > 0 and overlap > 0.5 * span_lo
        very_low = low_med < 0.05 * high_med
        before = [vs[i] for i in high if ts[i] < tlo0]
        after = [vs[i] for i in high if ts[i] > tlo1]
        returns = bool(before and after) and abs(
            math.log(med(before)) - math.log(med(after))) < 0.69
        if interleaved or very_low or returns:
            # Split in the middle of the gap (geometric mean), so a
            # reading just below the first high value is not lost.
            mid = math.sqrt(max(lo_max, 1e-12) * hi_min)
            if best is None or gap > best[0] or (
                    gap == best[0] and sep > best[1]):
                best = (gap, sep, mid)
    return best[2] if best else None


def active_mask(ts, vs):
    """True for active readings; low inactive floor readings are False."""
    n = len(ts)
    active = [True] * n
    depth = 0
    while True:
        idx = [i for i in range(n) if active[i]]
        if len(idx) < 4:
            break
        b = _floor_split(ts, vs, idx)
        if b is None:
            break
        excluded = [i for i in idx if vs[i] < b]
        if depth >= 1 and excluded:
            # Never re-split away a large persistent low group: that is a
            # real baseline below a step, not a floor sub-cluster.
            frac_n = len(excluded) / len(idx)
            span_ex = ts[excluded[-1]] - ts[excluded[0]]
            span_all = ts[idx[-1]] - ts[idx[0]]
            if frac_n > 0.25 and span_all > 0 and span_ex > 0.25 * span_all:
                break
        active = [active[i] and vs[i] >= b for i in range(n)]
        depth += 1
    return active


# ------------------------------------------------------------------- glitches

def glitch_mask(ts, logs, active):
    """Isolated single readings far from their neighbours in log space."""
    idx = [i for i in range(len(ts)) if active[i]]
    gl = [False] * len(ts)
    for pos, i in enumerate(idx):
        near = idx[max(0, pos - 4):pos] + idx[pos + 1:pos + 5]
        if len(near) < 3:
            continue
        vals = [logs[j] for j in near]
        m = med(vals)
        if abs(logs[i] - m) > math.log(2.5) and mad(vals, m) < 0.25:
            # A genuine peak has a similarly-high neighbour; an isolated
            # glitch stands alone.
            if not any(abs(logs[j] - logs[i]) < 0.5 for j in near):
                gl[i] = True
    return gl


# ---------------------------------------------------------------------- bins

def build_bins(ts, logs, keep):
    """Time bins of median log level; returns [(centre, level, count)]."""
    if not keep:
        return [], 3.0
    t0, t1 = ts[keep[0]], ts[keep[-1]]
    span = max(t1 - t0, 1.0)
    width = max(3.0, min(10.0, span / 25.0))
    buckets = {}
    for i in keep:
        buckets.setdefault(int((ts[i] - t0) // width), []).append(logs[i])
    out = []
    for k in sorted(buckets):
        vals = buckets[k]
        out.append((t0 + (k + 0.5) * width, med(vals), len(vals)))
    return out, width


def theil_sen(xs, ys):
    """Robust slope of ys vs xs (median pairwise slope)."""
    slopes = []
    n = len(xs)
    for i in range(n):
        for j in range(i + 1, n):
            if xs[j] != xs[i]:
                slopes.append((ys[j] - ys[i]) / (xs[j] - xs[i]))
    return med(slopes) if slopes else 0.0


def _episodes(levels, centres, counts, thresh, width):
    """Maximal runs of bins above thresh: (start, end, peak, n_readings).

    A run also breaks across a long stretch with no bins at all (an
    inactive gap), so an elevation before a gap and readings after it are
    separate episodes.
    """
    eps = []
    j = 0
    while j < len(levels):
        if levels[j] > thresh:
            k = j
            peak = levels[j]
            cnt = 0
            while k < len(levels) and levels[k] > thresh:
                if k > j and centres[k] - centres[k - 1] > 2.5 * width:
                    break
                peak = max(peak, levels[k])
                cnt += counts[k]
                k += 1
            eps.append((centres[j], centres[k - 1], peak, cnt))
            j = k
        else:
            j += 1
    return eps


# ------------------------------------------------------------------ classify

def classify(ts, vs):
    n = len(ts)
    if n < 4:
        return "insufficient_data", None
    act = active_mask(ts, vs)
    at = [ts[i] for i in range(n) if act[i]]
    if len(at) < 15:
        return "insufficient_data", None
    if at[-1] - at[0] < 14.0:
        return "insufficient_data", None

    logs = [math.log(v) if v > 0 else math.log(1e-12) for v in vs]
    gl = glitch_mask(ts, logs, act)
    keep = [i for i in range(n) if act[i] and not gl[i]]
    if len(keep) < 15:
        keep = [i for i in range(n) if act[i]]
    bins, width = build_bins(ts, logs, keep)
    if len(bins) < 4:
        return "insufficient_data", None
    centres = [b[0] for b in bins]
    levels = [b[1] for b in bins]
    counts = [b[2] for b in bins]

    t_start, t_end = ts[keep[0]], ts[keep[-1]]
    span = t_end - t_start
    # Baseline and end levels from raw readings (bin medians can straddle a
    # level change and skew these by a whole bin).
    pre_vals = [logs[i] for i in keep if ts[i] <= t_start + 0.3 * span]
    L0 = med(pre_vals) if pre_vals else levels[0]
    near = [x for x in pre_vals if x <= L0 + 0.15]
    if near:
        L0 = med(near)
    tail_vals = [logs[i] for i in keep
                 if ts[i] >= centres[-2] - width / 2] if len(centres) >= 2 \
        else [logs[i] for i in keep]
    if len(tail_vals) < 3:
        tail_vals = [logs[i] for i in keep
                     if ts[i] >= t_end - max(10.0, 0.15 * span)]
    Lend = med(tail_vals) if tail_vals else med(levels[-3:])
    thresh = L0 + 0.15
    eps = _episodes(levels, centres, counts, thresh, width)

    # ---- recurring operating levels --------------------------------------
    if len(eps) >= 2 and Lend - L0 < 0.12:
        peaks = sorted(e[2] for e in eps)
        separated = False
        for a in range(len(eps)):
            for b in range(a + 1, len(eps)):
                between = [lv for c, lv in zip(centres, levels)
                           if eps[a][1] < c < eps[b][0] and lv <= thresh]
                if between and abs(eps[a][2] - eps[b][2]) < 0.25:
                    separated = True
        if separated:
            return "no_change", None

    # ---- spike: an episode that rises to a peak and recovers -------------
    for (s0, s1, pk, cnt) in eps:
        ep_readings = [i for i in keep if s0 - width <= ts[i] <= s1 + width
                       and logs[i] > thresh]
        ep_span = (ts[ep_readings[-1]] - ts[ep_readings[0]]
                   if len(ep_readings) >= 2 else 0.0)
        if len(ep_readings) < 3 or ep_span < 2.0:
            continue
        peak_raw = max(logs[i] for i in ep_readings)
        if Lend - L0 >= 0.5 * (peak_raw - L0):
            continue
        # Recovery: at least two bins after the episode back near baseline.
        after = [lv for c, lv in zip(centres, levels)
                 if c > s1 and lv < L0 + 0.5 * (peak_raw - L0)]
        if len(after) < 2:
            continue
        # Solid baseline before the episode.
        base_before = [i for i in keep if ts[i] < s0 - width
                       and logs[i] <= thresh]
        if len(base_before) < 6:
            continue
        if ts[base_before[-1]] - ts[base_before[0]] < 10.0:
            continue
        # A restart transient starts near its peak right after inactivity
        # and decays back; a spike rises to its peak.
        ep_sorted = sorted(ep_readings, key=lambda i: ts[i])
        first_val = logs[ep_sorted[0]]
        last_val = logs[ep_sorted[-1]]
        gap_before = ts[ep_sorted[0]] - (
            ts[base_before[-1]] if base_before else ts[ep_sorted[0]])
        transient = (gap_before >= 5.0 and first_val >= peak_raw - 0.15
                     and last_val <= L0 + 0.20)
        if transient:
            continue
        onset = _argmax_onset(ts, logs, keep, s0, width)
        if onset is None:
            continue
        pre_n = [i for i in keep if ts[i] < onset]
        post_n = [i for i in keep if ts[i] >= onset]
        if len(pre_n) >= 6 and len(post_n) >= 7 \
                and ts[pre_n[-1]] - ts[pre_n[0]] >= 10.0 \
                and ts[post_n[-1]] - ts[post_n[0]] >= 14.0:
            return "spike_recovery", onset
        return "insufficient_data", None

    # ---- abrupt jump / linear trend ---------------------------------------
    best_jump, best_j = 0.0, -1
    for j in range(2, len(bins) - 1):
        before = med(levels[max(0, j - 3):j])
        after = med(levels[j:min(len(bins), j + 3)])
        d = after - before
        if d > best_jump:
            best_jump, best_j = d, j
    slope = theil_sen(centres, levels)
    total_trend = slope * (centres[-1] - centres[0])
    has_jump = best_jump >= 0.12
    has_trend = total_trend >= 0.25 and slope > 0

    if not has_jump and not has_trend:
        return _tail_or_none(ts, vs, logs, act, gl, keep, L0)

    # ---- onset bin ---------------------------------------------------------
    # Continuous hockey-stick fit (flat at L0, then a line starting at L0
    # at the breakpoint). The continuity makes the breakpoint sharp; it is
    # the anchor for gradual rises, where a threshold crossing lags.
    best_loss, hockey_bin = None, best_j if best_j >= 0 else len(bins) // 2
    for j in range(2, len(bins) - 2):
        base = med(levels[:j])
        loss = sum(abs(x - base) for x in levels[:j])
        num = den = 0.0
        for c, y in zip(centres[j:], levels[j:]):
            num += (c - centres[j]) * (y - base)
            den += (c - centres[j]) ** 2
        s = max(0.0, num / den) if den > 0 else 0.0
        loss += sum(abs(y - (base + s * (c - centres[j])))
                    for c, y in zip(centres[j:], levels[j:]))
        if best_loss is None or loss < best_loss:
            best_loss, hockey_bin = loss, j
    if has_jump:
        # Shape is decided from the jump: a rise that also jumps must not
        # have its post-onset segment start mid-rise (the hockey fit lands
        # early on steps and would make a plateau look like a rise).
        target = med(levels[best_j:min(len(bins), best_j + 3)])
        cut = L0 + 0.35 * (target - L0)
        onset_bin = best_j
        while onset_bin > 0 and levels[onset_bin - 1] >= cut:
            onset_bin -= 1
    else:
        onset_bin = hockey_bin
    kind_hint = "rise" if has_trend and not has_jump else "step"

    # ---- post-onset shape --------------------------------------------------
    # Decide from the hockey-stick segment: a rise climbs gradually, so
    # its total climb is spread over many bins; a step climbs in one jump,
    # so the biggest single adjacent-bin jump is nearly the whole climb.
    # The hockey breakpoint sits at or just before the true onset, so the
    # segment from it covers the whole change either way.
    post = levels[hockey_bin:]
    post_c = centres[hockey_bin:]
    early = med(post[:2])
    late = med(post[-2:])
    climb = late - early
    # Biggest two-bin climb: a step smeared across two bins still shows
    # its full size here, while a gradual rise climbs only a little per
    # bin. Also the level must still be climbing near the end: a ramp
    # that settles on a plateau is a step, however gradual the ramp was.
    post_jump = max((post[i + 2] - post[i] for i in range(len(post) - 2)),
                    default=0.0)
    mid_late = med(post[len(post) // 2:3 * len(post) // 4]) \
        if len(post) >= 4 else early
    if climb >= 0.30 and post_jump <= 0.60 * climb \
            and late - mid_late >= 0.08:
        label, target, frac = "sustained_rise", late, 0.10
    else:
        label, target, frac = "step_stable", late, 0.30

    # A rise departs gradually: compare the median level in the 21 days
    # after a candidate time with the 21 days before it (cycles average
    # out); fall back to a low-threshold crossing if that gives nothing.
    # A step/spike departs abruptly: the split that maximises the
    # before/after 5-reading median difference is the onset.
    if label == "sustained_rise":
        onset = _window_onset(ts, logs, keep, centres[hockey_bin], width,
                               span)
        if onset is None:
            pre_sm = []
            anchor_vals = [(ts[i], logs[i]) for i in keep
                           if ts[i] < centres[hockey_bin]]
            for k in range(len(anchor_vals)):
                lo = max(0, k - 1)
                hi = min(len(anchor_vals), k + 2)
                pre_sm.append(med([v for _, v in anchor_vals[lo:hi]]))
            floor_excess = 2.0 * mad(pre_sm, L0) if pre_sm else 0.0
            onset = _refine_onset(ts, logs, keep, centres[hockey_bin], L0,
                                   target, 0.06, width, persist_days=7.0,
                                   floor_excess=floor_excess)
    else:
        onset = _argmax_onset(ts, logs, keep, centres[onset_bin], width)
    if onset is None:
        return "insufficient_data", None
    pre_n = [i for i in keep if ts[i] < onset]
    post_n = [i for i in keep if ts[i] >= onset]
    if len(pre_n) < 6 or len(post_n) < 7:
        return "insufficient_data", None
    if pre_n and ts[pre_n[-1]] - ts[pre_n[0]] < 10.0:
        return "insufficient_data", None
    if post_n and ts[post_n[-1]] - ts[post_n[0]] < 14.0:
        return "insufficient_data", None
    return label, onset


def _med_capped(xs, cap=300):
    """Median of xs, subsampled to at most cap values for speed."""
    if len(xs) > cap:
        step = len(xs) / float(cap)
        xs = [xs[int(k * step)] for k in range(cap)]
    return med(xs)


def _argmax_onset(ts, logs, keep, anchor_t, width):
    """Onset for an abrupt change: the split maximising the difference
    between the median log level of the next 5 readings and the previous 5
    readings, searched near the anchor. Reading-count windows (not time
    windows) so a change across an inactive gap still splits cleanly.
    Reported as the midpoint bracketing it."""
    K = 5
    best = None
    for p, i in enumerate(keep):
        if not (anchor_t - 2 * width <= ts[i] <= anchor_t + 2 * width):
            continue
        if p < 2 or len(keep) - p < 2:
            continue
        before = [logs[k] for k in keep[max(0, p - K):p]]
        after = [logs[k] for k in keep[p:min(len(keep), p + K)]]
        if len(before) < 2 or len(after) < 2:
            continue
        d = med(after) - med(before)
        if best is None or d > best[0]:
            best = (d, i)
    if best is None:
        return None
    i = best[1]
    prev = [ts[k] for k in keep if ts[k] < ts[i]]
    return 0.5 * (prev[-1] + ts[i]) if prev else ts[i]


def _window_onset(ts, logs, keep, anchor_t, width, span):
    """Onset for a gradual rise: compare the median log level in the 21
    days after a candidate time with the 21 days before it. The onset is
    the first time that difference reaches half its maximum near the
    anchor. Windows stop at inactive gaps, so a gap cannot inflate the
    difference by reaching far past it. Cycles average out over 21 days."""
    W = min(21.0, max(7.0, span / 3.0))
    cands = [p for p, i in enumerate(keep)
             if anchor_t - 2 * width <= ts[i] <= anchor_t + 5 * width]
    if len(cands) > 120:
        step = len(cands) / 120.0
        cands = [cands[int(k * step)] for k in range(120)]
    diffs = {}
    for p in cands:
        t = ts[keep[p]]
        before = []
        for q in range(p - 1, -1, -1):
            if ts[keep[p]] - ts[keep[q]] > W:
                break
            if before and ts[keep[q + 1]] - ts[keep[q]] > 7.0:
                break
            before.append(logs[keep[q]])
        after = []
        for q in range(p, len(keep)):
            if ts[keep[q]] - ts[keep[p]] > W:
                break
            if after and ts[keep[q]] - ts[keep[q - 1]] > 7.0:
                break
            after.append(logs[keep[q]])
        if len(before) < 3 or len(after) < 3:
            continue
        diffs[t] = _med_capped(after) - _med_capped(before)
    if not diffs:
        return None
    dmax = max(diffs.values())
    if dmax < 0.10:
        return None
    for t in sorted(diffs):
        if diffs[t] >= 0.5 * dmax:
            prev = [ts[k] for k in keep if ts[k] < t]
            return 0.5 * (prev[-1] + t) if prev else t
    return None


def _refine_onset(ts, logs, keep, anchor_t, L0, target, frac, width,
                  persist_days=0.0, floor_excess=0.0):
    """First persistent crossing of L0 + max(frac*(target-L0), floor_excess)
    on raw readings, searched from one bin before the anchor time. With
    persist_days > 0, a crossing counts only if the median of the following
    persist_days of smoothed readings stays above the cut (defeats cycles);
    otherwise the next few smoothed readings must stay above it."""
    cut = L0 + max(frac * (target - L0), floor_excess)
    if target - L0 < 0.05:
        return None
    start_t = anchor_t - width
    vals = [(ts[i], logs[i]) for i in keep if ts[i] >= start_t]
    if not vals:
        vals = [(ts[i], logs[i]) for i in keep]
    sm = []
    for k in range(len(vals)):
        lo = max(0, k - 1)
        hi = min(len(vals), k + 2)
        sm.append(med([v for _, v in vals[lo:hi]]))
    for k in range(len(vals)):
        if sm[k] <= cut:
            continue
        if persist_days > 0:
            fwd = [sm[m] for m in range(k + 1, len(vals))
                   if vals[m][0] <= vals[k][0] + persist_days]
            if len(fwd) >= 2 and med(fwd) <= cut:
                continue
        else:
            nxt = sm[k + 1:k + 4]
            if len(nxt) >= 2 and sum(1 for x in nxt if x > cut) < 2:
                continue
        if k == 0:
            prev = [ts[i] for i in keep if ts[i] < vals[0][0]]
            return vals[0][0] if not prev else 0.5 * (prev[-1] + vals[0][0])
        return 0.5 * (vals[k - 1][0] + vals[k][0])
    return None


def _tail_or_none(ts, vs, logs, act, gl, keep, L0):
    """Rule C: clear upward departure only at the very end, 2-5 elevated
    readings inside 7 days -> insufficient_data; else no_change."""
    cut = L0 + 0.15
    tail = []
    for i in reversed(keep):
        if logs[i] <= cut:
            break
        tail.append(i)
    tail.reverse()
    if not (2 <= len(tail) <= 5):
        return "no_change", None
    # A genuine departure jumps from the baseline: the readings just
    # before the tail must still be at baseline level, and the tail must
    # sit clearly above them. A slow drift that merely ends above the
    # cut is not a departure.
    pre_tail = [logs[i] for i in keep if ts[i] < ts[tail[0]]][-5:]
    if not pre_tail:
        return "no_change", None
    if med(pre_tail) > L0 + 0.05:
        return "no_change", None
    if med([logs[i] for i in tail]) - med(pre_tail) < 0.15:
        return "no_change", None
    # A decaying tail is a restart transient, not a departure.
    if len(tail) >= 3 and logs[tail[0]] >= logs[tail[-1]] + 0.10:
        return "no_change", None
    # A return to an earlier high regime does not trigger C.
    tail_level = med([logs[i] for i in tail])
    earlier_high = [logs[i] for i in keep if ts[i] < ts[tail[0]]
                    and logs[i] > L0 + 0.15]
    if earlier_high and abs(med(earlier_high) - tail_level) < 0.15:
        return "no_change", None
    first_tail_t = ts[tail[0]]
    pre_active = [ts[i] for i in range(len(ts))
                  if act[i] and ts[i] < first_tail_t]
    if not pre_active:
        return "no_change", None
    mid = 0.5 * (pre_active[-1] + first_tail_t)
    last_active = max(ts[i] for i in range(len(ts)) if act[i])
    if last_active - mid < 7.0:
        return "insufficient_data", None
    return "no_change", None


# ---------------------------------------------------------------------- main

def run_case(data):
    ts = [float(x) for x in data["timestamps"]]
    vs = [float(x) for x in data["values"]]
    label, onset = classify(ts, vs)
    return {"label": label, "onset_time": onset}


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    for name in sorted(os.listdir(in_dir)):
        if not name.endswith(".in"):
            continue
        stem = name[:-3]
        with open(os.path.join(in_dir, name), "r", encoding="utf-8") as fh:
            data = json.loads(fh.read())
        result = run_case(data)
        with open(os.path.join(out_dir, stem + ".out"), "w",
                  encoding="utf-8") as fh:
            fh.write(json.dumps(result) + "\n")


if __name__ == "__main__":
    main()
