"""Single-frame double white stripe review for rear views."""

from itertools import combinations

import cv2 as cv
import numpy as np

from .wheel import paint, runs


def wheel_pairs(gray, box, dark):
    """Look for two separated dark tire edges at a common height under the bumper."""
    l, t, r, b = box
    w, h = r - l, b - t
    for y in range(b - int(0.06 * h), b - int(0.21 * h), -1):
        row = np.median(gray[y - 1 : y + 2, l:r], axis=0)
        edges = []
        for a, z in runs(row < dark):
            if a < 0.055 * w or z > 0.945 * w or not 0.018 * w <= z - a <= 0.16 * w:
                continue
            if np.mean(gray[y - 2 : y + 3, l + a : l + z] < dark) < 0.72:
                continue
            if min(row[a - 2 : a].mean(), row[z : z + 2].mean()) - row[a:z].mean() < 7:
                continue
            edges.append((l + a, l + z))
        for left, right in combinations(edges, 2):
            if left[1] > l + 0.36 * w or right[0] < l + 0.58 * w:
                continue
            if not 0.40 * w <= right[0] - left[1] <= 0.85 * w:
                continue
            if max(left[1] - left[0], right[1] - right[0]) < 0.045 * w:
                continue
            yield left, right, y


def distinct_stripes(gray, stripes):
    """Check full-width grayscale rows from the first to last visible stripe row."""
    lines = np.asarray(stripes)
    first, last = lines[0, :, 1].astype(int)
    rows = np.arange(first, last + 1)
    left, right = (np.interp(rows, line[:, 1], line[:, 0]) for line in lines)
    spacing = right - left

    def sample(offset):
        x = np.rint(left + offset * spacing).astype(int)
        return gray[rows - first, x].astype(float)

    # Sample half a stripe spacing beyond each center. A wide solid marking
    # can produce two bright edges in the mask but has no dark center gap.
    if (
        np.any(spacing <= 0)
        or np.any(left - 0.5 * spacing < 0)
        or np.any(right + 0.5 * spacing > gray.shape[1] - 1)
    ):
        return False
    paint_level = np.minimum(sample(0), sample(1))
    background = np.maximum.reduce([sample(-0.5), sample(0.5), sample(1.5)])
    return np.mean(paint_level - background >= 22) >= 0.75


def straddle(frame, box, cfg):
    l, t, r, b = map(int, box)
    w, h = r - l, b - t
    if (
        w < cfg["min_width"]
        or h < max(60, 0.54 * w)
        or l <= 0
        or t <= 0
        or r >= frame.shape[1]
        or b + 0.05 * w >= frame.shape[0]
    ):
        return None
    top = b - int(0.24 * h) - 4
    roi = frame[top : b + int(0.23 * w), l:r]
    gray = cv.cvtColor(roi, cv.COLOR_BGR2GRAY)
    pairs = list(wheel_pairs(gray, (0, t - top, w, b - top), cfg["dark"]))
    if not pairs:
        return None
    blue, green, red = cv.split(roi)
    # Local contrast keeps paint visible in shadow.
    floor = cv.erode(gray, np.ones((1, max(5, int(0.13 * w))), np.uint8))
    mask = (
        (gray >= 48)
        & (gray.astype(float) >= floor.astype(float) + 22)
        & (blue >= 0.8 * green)
        & (green >= 0.62 * blue)
        & (red >= 0.26 * green)
    )
    for left, right, y in pairs:
        level = max(y + 1, b - top - int(0.035 * h))
        result = paint(mask, (left[1], right[0], level), w, between=True)
        if not result:
            continue
        for line in result["stripes"]:
            for point in line:
                point[0] += l
                point[1] += top
        # Slanted stripes can leave the vehicle crop below the wheels.
        # Check the selected fit against the full width of the visible road.
        first, last = result["stripes"][0]
        road = cv.cvtColor(frame[first[1] : last[1] + 1], cv.COLOR_BGR2GRAY)
        if not distinct_stripes(road, result["stripes"]):
            return None
        result.update(
            wheels=[[l + a, l + z, y + top] for a, z in (left, right)],
            box=[l, t, r, b],
            level=level + top,
        )
        return result
    return None


def box_overlap(a, b):
    x, y, r, s = a
    u, v, w, h = b
    intersection = max(0, min(r, w) - max(x, u)) * max(0, min(s, h) - max(y, v))
    return intersection / ((r - x) * (s - y) + (w - u) * (h - v) - intersection)


def clarity(hit):
    """Prefer more wheel clearance and less projected paint."""
    visible = min(end[1] - start[1] for start, end in hit["stripes"])
    return hit["clearance_px"] * visible / (visible + hit["gap_px"])


def candidates(hits, max_gap):
    """Associate nearby boxes once per frame. Retain isolated observations."""
    groups = []
    active = []
    for i, hit in enumerate(hits):
        active = [
            g for g in active if hit["time_s"] - hits[g[-1]]["time_s"] <= max_gap + 1e-9
        ]
        matches = [
            (box_overlap(hit["box"], hits[g[-1]]["box"]), g)
            for g in active
            if hits[g[-1]]["frame_index"] < hit["frame_index"]
        ]
        overlap, group = max(matches, key=lambda m: m[0], default=(0, None))
        if overlap < 0.5:
            group = []
            groups.append(group)
            active.append(group)
        group.append(i)
    result = []
    for group in groups:
        best = max(group, key=lambda i: clarity(hits[i]))
        result.append(
            {
                "start_s": hits[group[0]]["time_s"],
                "end_s": hits[group[-1]]["time_s"],
                "observation_indices": group,
                "best_frame": hits[best]["frame_index"],
                "best_time_s": hits[best]["time_s"],
                "image": f"sample-{best}.png",
            }
        )
    return result
