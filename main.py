"""Vibration trend classification and onset estimation.

Reads one JSON line {"timestamps": [...], "values": [...]} from a .in file in
MAKEFUN_INPUT_DIR (default /input) and writes one JSON line
{"label": ..., "onset_time": ...} to the matching .out file in
MAKEFUN_OUTPUT_DIR (default /output).

Method (log10 space, values are positive amplitudes with multiplicative noise):
  * inactive floor readings are a tight low cluster separated from the active
    readings by a large log gap; they are excluded from the active set
  * isolated glitches are flagged against a rolling median but still count as
    active readings for the insufficient-data rules
  * rules A/B (too few active readings / too short active span) -> insufficient
  * binned 75th-percentile levels are scanned for a step, a sustained rise and
    a spike-with-recovery; rule C (tiny elevated tail) -> insufficient
Only the Python standard library is used. Deterministic: no randomness.

Input: one JSON line {"timestamps": [...], "values": [...]} per .in file.
Output: one JSON line {"label": ..., "onset_time": ...} per .out file, where
onset_time is null unless the label is sustained_rise, step_stable or
spike_recovery. Runs as `python3 -P -s main.py` with MAKEFUN_INPUT_DIR and
MAKEFUN_OUTPUT_DIR set by the harness; a malformed input file scores
insufficient_data rather than crashing the run.
"""

import json
import math
import os

LABELS = ("sustained_rise", "step_stable", "spike_recovery", "no_change",
          "insufficient_data")

# --- tunables (dex = log10 units) -------------------------------------------
FLOOR_GAP = 0.50        # log gap separating a floor cluster from active data
FLOOR_MAX_ABS = 0.25    # a floor cluster's largest value is a tiny amplitude
FLOOR_MAX_REL = 0.35    # ... and small vs the median active value
GLITCH_DEX = 0.45       # deviation from rolling median that marks a glitch
                        # (a 30x glitch on a floor reading lands only 0.6 dex
                        # above the baseline, so the threshold must stay low;
                        # a spike peak of 0.3-0.45 dex survives because the
                        # rolling median rises with a sustained spike)
STEP_MIN = 0.07         # smallest step worth calling a step
RISE_MIN = 0.20         # smallest end-minus-start rise worth calling a rise
SPIKE_MIN = 0.20        # smallest peak worth calling a spike
                        # (a single noisy group can reach 0.17 dex)
MIN_ACTIVE = 15
MIN_SPAN = 14.0
MIN_PRE_N = 6
MIN_PRE_SPAN = 10.0
MIN_POST_N = 7
MIN_POST_SPAN = 14.0


def median(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    m = n // 2
    if n % 2:
        return s[m]
    return 0.5 * (s[m - 1] + s[m])


def q75(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    return s[min(n - 1, (3 * n) // 4)]


def clamp(x, lo, hi):
    return lo if x < lo else hi if x > hi else x


def logv(v):
    try:
        v = float(v)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(v) or v <= 0:
        return None
    return math.log10(v)


def floor_cut(ys):
    """Return indices of readings judged inactive floor readings.

    Two passes. (1) Value pass: iteratively cut the lowest cluster when a
    large log gap separates it from the rest and the cluster is tiny in
    absolute and relative terms (relative to the values above the gap, not
    to the whole series). (2) Time pass: a floor block is a contiguous run
    of tiny readings in time; the value pass misses it when the baseline
    itself is low (the gap to the floor is under 0.5 dex), so also cut
    runs of 5+ consecutive readings that are tiny in absolute terms and
    at most 0.3x the local median. A scattered bimodal low level does not
    form long runs, so it is kept.
    """
    order = sorted(range(len(ys)), key=lambda i: ys[i])
    live = list(order)
    cut = set()
    while len(live) >= 4:
        vals = [ys[i] for i in live]
        done = False
        for k in range(len(vals) - 1):
            if vals[k + 1] - vals[k] < FLOOR_GAP:
                continue
            low = vals[:k + 1]
            high = vals[k + 1:]
            if len(low) < 3:
                continue
            if 10.0 ** low[-1] > FLOOR_MAX_ABS:
                continue
            if 10.0 ** low[-1] > FLOOR_MAX_REL * (10.0 ** median(high)):
                continue
            for i in live[:k + 1]:
                cut.add(i)
            live = live[k + 1:]
            done = True
            break
        if not done:
            break
    n = len(ys)
    k = 0
    while k < n:
        if 10.0 ** ys[k] <= FLOOR_MAX_ABS:
            j = k
            while j + 1 < n and 10.0 ** ys[j + 1] <= FLOOR_MAX_ABS:
                j += 1
            if j - k + 1 >= 5:
                lo = max(0, k - 10)
                hi = min(n, j + 11)
                neigh = [ys[x] for x in range(lo, hi)
                         if x < k or x > j]
                if neigh and 10.0 ** median(ys[k:j + 1]) <= 0.3 * (
                        10.0 ** median(neigh)):
                    for x in range(k, j + 1):
                        cut.add(x)
            k = j + 1
        else:
            k += 1
    return cut


def rolling_median(ys, w=5):
    n = len(ys)
    half = w // 2
    out = []
    for i in range(n):
        lo = max(0, i - half)
        hi = min(n, i + half + 1)
        out.append(median(ys[lo:hi]))
    return out


def trailing_median(ys, w=3):
    # causal median: only readings up to i, so a trigger cannot fire
    # before the change readings have arrived
    n = len(ys)
    out = []
    for i in range(n):
        lo = max(0, i - w + 1)
        out.append(median(ys[lo:i + 1]))
    return out


def classify(t, v):
    n = len(t)
    if n < 4 or len(v) != n:
        return "insufficient_data", None
    pairs = []
    for ti, vi in zip(t, v):
        try:
            ti = float(ti)
        except (TypeError, ValueError):
            continue
        y = logv(vi)
        if y is None or not math.isfinite(ti):
            continue
        pairs.append((ti, y))
    pairs.sort(key=lambda p: p[0])
    if len(pairs) < 4:
        return "insufficient_data", None
    ts = [p[0] for p in pairs]
    ys = [p[1] for p in pairs]
    t0, t1 = ts[0], ts[-1]

    # --- active set (exclude floor) -----------------------------------------
    floor_idx = floor_cut(ys)
    act = [i for i in range(len(pairs)) if i not in floor_idx]
    if len(act) < MIN_ACTIVE:
        return "insufficient_data", None
    at = [ts[i] for i in act]
    if at[-1] - at[0] < MIN_SPAN:
        return "insufficient_data", None

    # --- glitch flagging (kept in active set for rules A/B) -----------------
    ays = [ys[i] for i in act]
    ats = at
    rm = rolling_median(ays)
    clean = [k for k in range(len(act)) if abs(ays[k] - rm[k]) <= GLITCH_DEX]
    if len(clean) < MIN_ACTIVE:
        clean = list(range(len(act)))
    ct = [ats[k] for k in clean]
    cy = [ays[k] for k in clean]

    # --- binned levels: equal-count groups (robust to gaps and uneven
    # sampling); 75th percentile per group tracks the upper operating level --
    m = min(30, max(8, len(clean) // 8))
    per = len(clean) // m
    rem = len(clean) % m
    blvl, btime, bcnt, bspan = [], [], [], []
    idx = 0
    for j in range(m):
        cnt = per + (1 if j < rem else 0)
        grp = cy[idx:idx + cnt]
        gt = ct[idx:idx + cnt]
        idx += cnt
        if grp:
            blvl.append(q75(grp))
            btime.append(median(gt))
            bcnt.append(len(grp))
            bspan.append((gt[0], gt[-1]))
    nb = len(blvl)
    if nb < 6:
        return "no_change", None
    span = ct[-1] - ct[0]
    if span <= 0:
        return "no_change", None

    # noise scale from the upper half of readings around their group q75
    res = []
    idx = 0
    for j in range(m):
        cnt = per + (1 if j < rem else 0)
        grp = cy[idx:idx + cnt]
        idx += cnt
        if grp:
            q = q75(grp)
            med = median(grp)
            for yv in grp:
                if yv >= med:
                    res.append(abs(yv - q))
    sigma = 1.4826 * median(res) if res else 0.02
    sigma = max(sigma, 0.005)
    med_cnt = median(bcnt) if bcnt else 1
    se = sigma / math.sqrt(max(1.0, med_cnt))

    q = max(3, nb // 4)
    early = median(blvl[:q])
    late = median(blvl[-q:])
    peak = max(blvl)
    peak_j = blvl.index(peak)
    mid_level = median(blvl[int(nb * 0.6):int(nb * 0.75)]) if nb >= 5 else late
    # biggest drop from the running maximum over the later groups: a real
    # rise does not fall back much, a spike (and its recovery) does
    tail = blvl[int(nb * 0.4):]
    drawdown = 0.0
    run_max = None
    for lv in tail:
        if run_max is None or lv > run_max:
            run_max = lv
        drawdown = max(drawdown, run_max - lv)

    # --- step scan -----------------------------------------------------------
    # best split by jump; among near-ties pick the split whose two regions
    # actually fit their levels (kills splits that straddle the change)
    best_jump = None
    for k in range(2, nb - 1):
        pre = median(blvl[:k])
        post = median(blvl[k:])
        if best_jump is None or post - pre > best_jump:
            best_jump = post - pre
    best_step = None
    best_cost = None
    for k in range(2, nb - 1):
        pre = median(blvl[:k])
        post = median(blvl[k:])
        jump = post - pre
        if jump < 0.95 * best_jump:
            continue
        cost = sum(abs(x - pre) for x in blvl[:k]) + sum(abs(x - post) for x in blvl[k:])
        if best_cost is None or cost < best_cost:
            best_cost = cost
            best_step = (jump, k, pre, post)
    step_ok = False
    step_k = step_pre = step_post = None
    if best_step is not None:
        jump, k, pre, post = best_step
        # the straddling groups (the last pre group and the first post
        # group) mix both levels, so the clean pre/post levels exclude
        # them; the jump is recomputed from the clean levels
        pre = median(blvl[:max(1, k - 1)])
        post = median(blvl[k + 1:]) if len(blvl[k + 1:]) >= 1 else post
        jump = post - pre
        # transition width from group spans: end of last group near pre to
        # start of first group near post
        lo_t = None
        hi_t = None
        for j in range(nb):
            if blvl[j] <= pre + 0.2 * jump:
                lo_t = bspan[j][1]
            if blvl[j] >= post - 0.2 * jump and hi_t is None:
                hi_t = bspan[j][0]
        trans = 0.0 if (lo_t is None or hi_t is None) else max(0.0, hi_t - lo_t)
        # pre/post regions must be internally stable (a bimodal mixture wobble
        # or a lone transient group is not a step): robust spread, dropping
        # the single most deviant group first, so one outlying group (a
        # bimodal-heavy group, or a group straddling the change) cannot
        # veto a real step
        def robust_spread(lvls):
            if len(lvls) <= 1:
                return 0.0
            med = median(lvls)
            worst = max(range(len(lvls)), key=lambda i: abs(lvls[i] - med))
            rest = [x for i, x in enumerate(lvls) if i != worst]
            med2 = median(rest)
            return 2.0 * median([abs(x - med2) for x in rest])
        pre_spread = robust_spread(blvl[:k])
        post_spread = robust_spread(blvl[k:])
        # the post region must sit near its own peak: a spike that only
        # partly recovers is not a step
        post_peak = max(blvl[k:])
        if (jump > max(STEP_MIN, 5.0 * se) and trans < 0.25 * span
                and pre_spread < 0.5 * jump and post_spread < 0.5 * jump
                and post_peak - post < 0.6 * jump):
            step_ok = True
            step_k, step_pre, step_post = k, pre, post

    # --- rise check ----------------------------------------------------------
    # a rise is still climbing at the end; a step has already plateaued by
    # 60-75% of the series (its late level equals its mid-late level). The
    # late climb is judged relative to the whole rise: a saturating rise
    # climbs little at the end but still climbs, while a step is flat -----
    late_rising = (late - mid_level) > max(0.02, 0.10 * (late - early))
    peak_at_end = peak_j >= (3 * nb) // 4
    adj = sorted((blvl[j + 1] - blvl[j] for j in range(nb - 1)), reverse=True)
    single_jump = (len(adj) >= 1 and adj[0] > 0.65 * (late - early)
                   and (len(adj) < 2 or adj[1] < 0.5 * adj[0]))
    rise_ok = ((late - early) > max(RISE_MIN, 6.0 * se) and peak_at_end
               and late_rising and drawdown <= 0.15 and not single_jump)

    # --- spike check ---------------------------------------------------------
    # the baseline is the lower of the two ends: a spike early in the series
    # inflates the first groups, a late one the last groups
    base = min(median(blvl[:q]), median(blvl[-q:]))
    spike_ok = False
    spike_j0 = spike_j1 = None
    if (peak - base) > max(SPIKE_MIN, 6.0 * se):
        thr = base + 0.5 * (peak - base)
        # contiguous run of groups above threshold around the peak group;
        # the region's end uses a higher threshold so the recovery tail
        # (still above the half-height line) does not stretch it to the
        # end of the series
        thr_hi = base + 0.75 * (peak - base)
        j0 = peak_j
        while j0 > 0 and blvl[j0 - 1] > thr:
            j0 -= 1
        j1 = peak_j
        while j1 < nb - 1 and blvl[j1 + 1] > thr_hi:
            j1 += 1
        # readings in the peak groups
        lo_t, hi_t = bspan[j0][0], bspan[j1][1]
        pk_t = [x for x in ct if lo_t <= x <= hi_t]
        pk_span = (max(pk_t) - min(pk_t)) if len(pk_t) > 1 else 0.0
        # the raw peak (a group level dilutes a short spike); recovery
        # is measured against it
        raw_peak = max([cy[x] for x in range(len(ct))
                        if lo_t <= ct[x] <= hi_t], default=peak)
        recovered = (late - base) < 0.75 * (raw_peak - base)
        # the peak must not sit at the very end: recovery must be observed
        if (len(pk_t) >= 5 and pk_span >= 2.0 and recovered
                and j1 < nb - 1):
            spike_ok = True
            spike_j0, spike_j1 = j0, j1

    # --- run-based spike fallback (sparse spikes: too few readings per group
    # for the group levels to show them) -------------------------------------
    run_spike = None
    if not spike_ok:
        thr_r = base + max(0.20, 5.0 * sigma)
        ncl = len(clean)
        kk = 0
        while kk < ncl:
            if cy[kk] > thr_r:
                # a run of elevated readings, tolerating one low reading
                # inside it (a bimodal low level or a glitch)
                jj = kk
                gap = 0
                above = [kk]
                while jj + 1 < ncl:
                    if cy[jj + 1] > thr_r:
                        jj += 1
                        above.append(jj)
                        gap = 0
                    elif gap == 0:
                        jj += 1
                        gap = 1
                    else:
                        break
                # a normal run needs 3+ elevated readings spanning 2+ days;
                # a single very high reading (0.35+ dex above baseline) that
                # the following readings return from is a spike too — a
                # glitch is 1.5+ dex, noise is 0.15 dex, so this band is a
                # spike's signature
                strong = (len(above) >= 1 and len(above) <= 2
                          and max(cy[x] for x in above) >= base + 0.30)
                if ((len(above) >= 3
                     and ct[above[-1]] - ct[above[0]] >= 2.0) or strong):
                    run_lvl = median([cy[x] for x in above])
                    after = [cy[x] for x in range(jj + 1, min(ncl, jj + 6))]
                    if (len(after) >= 3
                            and median(after) < base + 0.5 * (run_lvl - base)):
                        run_spike = (above[0], above[-1], run_lvl)
                        break
                kk = jj + 1
            else:
                kk += 1

    # the onset is the midpoint of the two readings bracketing the
    # transition, and the bracketing readings are the ORIGINAL ones: floor
    # or glitch readings cut from the clean set still bracket the change
    # (a step right after a floor block starts just before the first
    # post-step reading, not mid-gap)
    def bracket_mid(t_after):
        prev = None
        for x in ts:
            if x < t_after:
                prev = x
            else:
                break
        if prev is None:
            return t_after
        return 0.5 * (prev + t_after)

    # --- onset refinement: best split between two levels (prefix sums) ------
    def refine_onset(t_lo, t_hi, pre_lvl, post_lvl):
        idx = [k for k in range(len(ct)) if t_lo <= ct[k] <= t_hi]
        if len(idx) < 2:
            return None
        # prefix sums of |y - pre| and |y - post| over the window
        a = [abs(cy[k] - pre_lvl) for k in idx]
        b = [abs(cy[k] - post_lvl) for k in idx]
        pa = [0.0]
        pb = [0.0]
        for x, yv in zip(a, b):
            pa.append(pa[-1] + x)
            pb.append(pb[-1] + yv)
        best = None
        best_s = None
        for s in range(1, len(idx)):
            c = pa[s] + (pb[-1] - pb[s])
            if best is None or c < best:
                best = c
                best_s = s
        if best_s is None:
            return None
        return bracket_mid(ct[idx[best_s]])

    # first sustained departure of the smoothed level from pre_lvl inside
    # [t_lo, t_hi]: a ramp departs at its start (a split lands mid-ramp),
    # and a noise bump that dips back does not sustain. Uses a trailing
    # median so the trigger cannot fire before the change readings arrive.
    # `sustain` is how many following smoothed values must stay above the
    # threshold: long for a step (a noise excursion fades), short for a
    # spike (the peak is brief and the level recovers)
    def crossing_onset(t_lo, t_hi, pre_lvl, margin, sustain=5):
        thr = pre_lvl + margin
        sm = trailing_median(cy, 3)
        idx = [k for k in range(len(ct)) if t_lo <= ct[k] <= t_hi]
        for pos, k in enumerate(idx):
            if sm[k] > thr:
                nxt = [sm[x] for x in idx[pos:pos + sustain]]
                if (len(nxt) >= 2
                        and sum(1 for x in nxt if x > thr) >= 0.8 * len(nxt)):
                    return bracket_mid(ct[k])
        return None

    def confirm(onset):
        if onset is None:
            return False
        pre = [k for k in range(len(at)) if at[k] < onset]
        post = [k for k in range(len(at)) if at[k] >= onset]
        if len(pre) < MIN_PRE_N or len(post) < MIN_POST_N:
            return False
        if pre and (at[pre[-1]] - at[pre[0]]) < MIN_PRE_SPAN:
            return False
        if post and (at[post[-1]] - at[post[0]]) < MIN_POST_SPAN:
            return False
        return True

    # --- rise onset: first sustained departure of the smoothed level from
    # the early baseline (a lone transient bump does not count: the level
    # must stay above afterwards). The trigger margin stays 0.05 dex: a
    # smaller one fires on the transient bump in dev-1 (0.044 dex). For a
    # slow rise the reading-level crossing lags, so the binned group levels
    # (each averages ~10 readings) give a second, earlier estimate by
    # linear interpolation inside the first group above threshold -------
    def rise_onset():
        margin = max(0.05, 3.0 * se)
        thr = early + margin
        thr_lo = early + max(0.015, 1.0 * se)
        sm = rolling_median(cy, 5)
        ncl = len(ct)
        for i in range(ncl):
            if sm[i] > thr:
                nxt = sm[i:min(ncl, i + 10)]
                if (len(nxt) >= 3
                        and sum(1 for x in nxt if x > thr_lo) >= 0.7 * len(nxt)
                        and sm[-1] > thr):
                    t_r = bracket_mid(ct[i])
                    t_g = None
                    for j in range(1, nb):
                        if blvl[j] > thr:
                            if blvl[j] > blvl[j - 1]:
                                f = (thr - blvl[j - 1]) / (blvl[j] - blvl[j - 1])
                                t_g = (bspan[j - 1][1]
                                       + f * (bspan[j][1] - bspan[j - 1][1]))
                            break
                    if t_g is not None and 0 <= t_r - t_g <= 2.0:
                        return t_g
                    return t_r
        return None

    # --- decision ------------------------------------------------------------
    # the split is the anchor: the crossing corrects it only when it is
    # earlier (a ramp departs at its start, a split lands mid-ramp) and
    # close by; a crossing far earlier is a noise excursion that the
    # following change merely confirms
    def anchored_onset(t_lo, t_hi, pre_lvl, post_lvl, margin, sustain=5):
        split = refine_onset(t_lo, t_hi, pre_lvl, post_lvl)
        cross = crossing_onset(t_lo, t_hi, pre_lvl, margin, sustain)
        if (split is not None and cross is not None and cross < split
                and split - cross <= max(8.0, 0.05 * span)):
            return cross
        return split

    onset = None
    label = None
    if rise_ok:
        onset = rise_onset()
        if onset is None:
            onset = btime[peak_j]
        label = "sustained_rise"
    elif step_ok:
        t_lo = btime[max(0, step_k - 3)]
        t_hi = btime[min(nb - 1, step_k + 2)]
        onset = anchored_onset(t_lo, t_hi, step_pre, step_post,
                               max(0.03, 2.0 * se), sustain=10)
        if onset is None:
            onset = 0.5 * (btime[step_k - 1] + btime[step_k])
        label = "step_stable"
    elif spike_ok or run_spike is not None:
        if spike_ok:
            pk_lvl = median([blvl[j] for j in range(spike_j0, spike_j1 + 1)])
            # window ends at the peak region: readings after it have recovered
            # and must not drag the split late
            t_lo = btime[max(0, spike_j0 - 3)]
            t_hi = bspan[spike_j1][1]
            onset = anchored_onset(t_lo, t_hi, base, pk_lvl,
                                   max(0.03, 2.0 * se))
            if onset is None:
                onset = btime[spike_j0]
        else:
            kk, jj, run_lvl = run_spike
            t_lo = ct[max(0, kk - 5)]
            t_hi = ct[jj]
            onset = anchored_onset(t_lo, t_hi, base, run_lvl,
                                   max(0.03, 2.0 * se))
            if onset is None:
                onset = ct[kk]
        label = "spike_recovery"

    if label is not None:
        if confirm(onset):
            return label, round(clamp(onset, t0, t1), 4)
        # unconfirmed change: fall through to rule C / no_change checks below
        label = None
        onset = None

    # --- rule C: tiny elevated tail ------------------------------------------
    base_c = median(blvl[:max(1, int(nb * 0.7))])
    thr_e = base_c + max(0.15, 4.0 * sigma)
    tail = []
    for k in range(len(clean) - 1, -1, -1):
        if cy[k] > thr_e:
            tail.append(k)
        else:
            break
    if 2 <= len(tail) <= 5:
        tail = sorted(tail)
        t_first = ct[tail[0]]
        t_last = at[-1]
        prev = [x for x in at if x < t_first]
        t_pre = prev[-1] if prev else at[0]
        if t_last - 0.5 * (t_pre + t_first) < 7.0:
            # exclusions: restart transient / return to an earlier high regime
            tail_lvl = median([cy[k] for k in tail])
            earlier_max = max(blvl[:max(1, int(nb * 0.7))]) if nb else base
            is_return = tail_lvl < earlier_max + 0.10
            floor_before = any(i in floor_idx and t_first - 7.0 <= ts[i] < t_first
                               for i in range(len(ts)))
            gap_before = False
            if prev:
                gap_before = (t_first - t_pre) > 5.0
            if not is_return and not floor_before and not gap_before:
                return "insufficient_data", None

    return "no_change", None


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    try:
        names = sorted(os.listdir(in_dir))
    except OSError:
        return
    for name in names:
        if not name.endswith(".in"):
            continue
        stem = name[:-3]
        label, onset = "insufficient_data", None
        try:
            with open(os.path.join(in_dir, name), encoding="utf-8") as f:
                data = json.loads(f.read())
            label, onset = classify(data["timestamps"], data["values"])
        except Exception:
            label, onset = "insufficient_data", None
        if label not in LABELS:
            label, onset = "insufficient_data", None
        if label in ("sustained_rise", "step_stable", "spike_recovery"):
            if onset is None:
                label, onset = "no_change", None
            else:
                onset = round(float(onset), 4)
        else:
            onset = None
        with open(os.path.join(out_dir, stem + ".out"), "w", encoding="utf-8") as f:
            f.write(json.dumps({"label": label, "onset_time": onset},
                               separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
