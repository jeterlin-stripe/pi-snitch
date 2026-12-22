"""Offline, timestamp-based rear lamp blink screening for crossing review."""

import cv2 as cv
import numpy as np


def features(roi, amber):
    """Area fraction and bright-tail means for luminance and red emission."""
    gray = cv.cvtColor(roi, cv.COLOR_BGR2GRAY)

    def bright(values):
        flat = values.ravel()
        count = max(3, round(0.08 * flat.size))
        return float(np.partition(flat, -count)[-count:].mean())

    return [amber, bright(gray), bright(roi[:, :, 2])]


def _pulses(times, values):
    # Require a rise AND a return to baseline on the same channel.
    # Both flanks must be in the same uninterrupted piece of video.
    scale = np.array([0.02, 32.0, 40.0])
    scores = np.zeros_like(values, dtype=float)
    for i, t in enumerate(times):
        delta = times - t
        left = values[(delta >= -0.61) & (delta < -0.09)]
        right = values[(delta <= 0.61) & (delta > 0.09)]
        if min(len(left), len(right)) < 2:
            continue
        base = np.maximum(
            np.percentile(left, 20, axis=0), np.percentile(right, 20, axis=0)
        )
        scores[i] = (values[i] - base) / scale
    result = [[], []]
    for side in (0, 1):
        on = scores[:, side].max(axis=1) >= 1
        for a, b in np.flatnonzero(np.diff(np.r_[False, on, False])).reshape(-1, 2):
            if times[b - 1] - times[a] < 0.075 or b - a < 3:
                continue
            # Simultaneous changes are consistent with braking, hazards or exposure.
            other = scores[
                (times >= times[a] - 0.06) & (times <= times[b - 1] + 0.06), 1 - side
            ]
            if (other.max(axis=1) >= 0.75).sum() >= 2:
                continue
            result[side].append(float((times[a] + times[b - 1]) / 2))
    return result


def _regular(peaks):
    accepted = set()
    for a, b, c in zip(peaks, peaks[1:], peaks[2:], strict=False):
        short, long = sorted((b - a, c - b))
        if 0.38 <= short and long <= 1.25 and long <= 1.3 * short:
            accepted.update((a, b, c))
    return sorted(accepted)


def analyze(rows, direction, start, end):
    """Rows contain seconds and two feature triples, or None for unavailable regions."""
    segments = []
    current = []
    for t, left, right in rows:
        if left is None or right is None:
            current = []
            continue
        if not current or t - current[-1][0] > 0.12:
            current = []
            segments.append(current)
        current.append((t, left, right))
    flashes = {"left": [], "right": []}
    for segment in segments:
        times = np.array([row[0] for row in segment])
        values = np.array([row[1:] for row in segment], dtype=float)
        for side, pulses in zip(flashes, _pulses(times, values), strict=True):
            flashes[side].extend(_regular(pulses))
    result = {"direction": direction, "blink_centers_s": flashes}
    for phase, a, b in (("before", start - 2, start), ("during", start, end)):
        ts = [
            t
            for t, left, right in rows
            if a <= t < b and left is not None and right is not None
        ]
        hits = [t for t in flashes[direction] if a <= t < b]
        gap = max(np.diff([a, *ts, b]))
        status = "blink pattern" if hits else "no repeated blink detected"
        if hits and max(np.diff([a, *hits, b])) > 1.25:
            status = "partial blink pattern"
        if gap > 0.15:
            status = "incomplete coverage"
        result[phase] = {"status": status, "count": len(hits), "max_gap_s": float(gap)}
    return result
