"""Local tire/paint proximity review. All geometry uses native upright pixels."""

from collections import defaultdict
from itertools import pairwise

import cv2 as cv
import numpy as np


def runs(row):
    edges = np.flatnonzero(np.diff(np.r_[False, row, False]))
    return [(int(a), int(b)) for a, b in edges.reshape(-1, 2)]


def tread(gray, box, side, dark):
    """Find a bounded, persistent dark tread with a lower edge against the road."""
    l, top, r, b = box
    w = r - l
    h = b - top
    sign = 1 if side == "left" else -1
    edge = l if sign == 1 else r
    lo, hi = sorted([edge, edge + sign * int(0.42 * w)])
    candidates = []
    for y in range(b - int(0.15 * h), b - max(2, int(0.02 * h)), 2):
        for a, z in runs(gray[y, lo:hi] < dark):
            if a == 0 or z == hi - lo or not 0.055 * w <= z - a <= 0.185 * w:
                continue
            a += lo
            z += lo
            x = (a + z) // 2
            if not 0.065 <= sign * (x - edge) / w <= 0.325:
                continue
            pad = max(2, (z - a) // 5)
            inner = slice(a + pad, z - pad)
            center = np.median(gray[y - 1 : y + 2, inner])
            contrast = (
                min(
                    np.median(gray[y - 1 : y + 2, a - pad : a]),
                    np.median(gray[y - 1 : y + 2, z : z + pad]),
                )
                - center
            )
            if contrast < 12:
                continue
            profile = np.median(gray[y : b + int(0.07 * h), inner], axis=1)
            bright = np.flatnonzero(
                (profile[:-2] >= dark) & (profile[1:-1] >= dark) & (profile[2:] >= dark)
            )
            if not len(bright):
                continue
            depth = int(bright[0])
            foot = y + depth
            if depth < max(4, 0.035 * h) or abs(foot - b) > 0.08 * h:
                continue
            if np.mean(gray[y:foot, inner] < dark) < 0.75:
                continue
            candidates.append(
                (depth * min(float(contrast), 40), a + pad, z - pad, foot)
            )
    if candidates:
        _, a, z, y = max(candidates)
        return a, z, y
    return None


def paint(mask, foot, width, *, between=False):
    """Fit two separate stripes below the tire, allowing only a short occluded tip."""
    a, b, y = foot
    x = (a + b) // 2
    lo = max(0, x - int(0.65 * width))
    hi = min(mask.shape[1], x + int(0.65 * width))
    if between:
        lo, hi = (
            max(0, a - int(0.22 * width)),
            min(mask.shape[1], b + int(0.22 * width)),
        )
    chains = []
    for row in range(y, min(mask.shape[0], y + int(0.32 * width)), 2):
        marks = [
            (l + lo, r + lo)
            for l, r in runs(mask[row, lo:hi])
            if 3 <= r - l <= 0.16 * width
        ]
        for (l, r), (u, v) in pairwise(marks):
            size = (r - l + v - u) / 2
            if (
                not 0.45 < (r - l) / (v - u) < 2.2
                or not max(2, 0.24 * size) <= u - r <= 2.1 * size
            ):
                continue
            p = (row, (l + r) / 2, (u + v) / 2, size)
            options = []
            for chain in chains:
                py, pl, pr, _ = chain[-1]
                dist = max(abs(p[1] - pl), abs(p[2] - pr))
                if 0 < row - py <= 6 and dist <= 2.7 * (row - py):
                    options.append((dist, chain))
            if options:
                min(options, key=lambda item: item[0])[1].append(p)
            else:
                chains.append([p])
    for chain in sorted(chains, key=len, reverse=True):
        yy, left, right, sizes = np.array(chain).T
        gap = yy[0] - y
        if (
            gap > (0.085 * width if between else min(16, 0.055 * width))
            or yy[-1] - yy[0]
            < (max(6, 0.029 * width) if between else max(18, 0.08 * width))
            or len(yy) * 2 < 0.8 * (yy[-1] - yy[0])
        ):
            continue
        lines = np.column_stack((left, right))
        fit = np.polyfit(yy - y, lines, 1)
        error = np.percentile(abs(lines - ((yy - y)[:, None] * fit[0] + fit[1])), 90)
        if error > max(2, 0.2 * np.median(sizes)) or abs(fit[0, 0] - fit[0, 1]) > 0.45:
            continue
        near = fit[1]
        if near[1] - near[0] < 3:
            continue
        half = float(np.median(sizes[:4])) / 2
        if between:
            margin = min(near[0] - half - a, b - near[1] - half)
            if (
                margin < 0.015 * width
                or not 0.014 * width <= half * 2 <= 0.095 * width
                or near[1] - near[0] < half * 2.3
            ):
                continue
            return {
                "gap_px": int(gap),
                "clearance_px": round(float(margin), 1),
                "stripes": [
                    [
                        [float(near[i] + fit[0, i] * (row - y)), int(row)]
                        for row in (yy[0], yy[-1])
                    ]
                    for i in range(2)
                ],
            }
        for j, c in enumerate(near):
            overlap = min(b, c + half) - max(a, c - half)
            if overlap < 0.3 * min(b - a, 2 * half):
                continue
            return {
                "stripe": ("left", "right")[j],
                "gap_px": int(gap),
                "estimated_overlap_px": round(float(overlap), 1),
                "stripes": [
                    [
                        [float(near[i] + fit[0, i] * (row - y)), int(row)]
                        for row in (yy[0], yy[-1])
                    ]
                    for i in range(2)
                ],
            }
    return None


def inspect_car(frame, box, cfg):
    l, t, r, b = map(int, box)
    h, w = frame.shape[:2]
    width = r - l
    if (
        width < cfg["min_width"]
        or b - t < 60
        or l <= 0
        or r >= w
        or t <= 1
        or b + 0.1 * (b - t) >= h
    ):
        return []
    # Restrict computation to the vehicle's lower edge and adjacent road.
    x0 = max(0, l - width)
    y0 = max(0, b - int(0.2 * (b - t)) - 3)
    roi = frame[y0 : b + int(0.4 * width), x0 : r + width]
    gray = cv.GaussianBlur(cv.cvtColor(roi, cv.COLOR_BGR2GRAY), (3, 3), 0)
    blue, green, red = cv.split(roi)
    # This profile admits cool light, rejects yellow paint and saturated lamps.
    mask = (
        (gray >= cfg["brightness"])
        & (blue >= green * 0.78)
        & (red >= green * 0.3)
        & (green >= blue * 0.62)
    )
    hits = []
    for side in ("left", "right"):
        foot = tread(gray, (l - x0, t - y0, r - x0, b - y0), side, cfg["dark"])
        if not foot:
            continue
        evidence = paint(mask, foot, width)
        if not evidence:
            continue
        a, z, y = foot
        evidence.update(wheel=side, tread=[a + x0, z + x0, y + y0])
        for seg in evidence["stripes"]:
            for point in seg:
                point[0] += x0
                point[1] += y0
        hits.append(evidence)
    return hits


def episodes(observations, cfg):
    groups = defaultdict(list)
    for obs in observations:
        key = (obs["track"], obs["wheel"], obs["stripe"])
        seq = groups[key]
        if (
            not seq
            or obs["time_s"] - seq[-1][-1]["time_s"] > cfg["max_gap"] + 1e-9
            or obs["time_s"] <= seq[-1][-1]["time_s"]
        ):
            seq.append([])
        seq[-1].append(obs)
    return sorted(
        [
            group
            for seq in groups.values()
            for group in seq
            if len(group) >= cfg["min_samples"]
        ],
        key=lambda g: g[0]["time_s"],
    )
