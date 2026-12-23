"""Experimental longitudinal road markings in upright, normalized image coordinates."""

import itertools
from collections import Counter
from dataclasses import dataclass

import cv2 as cv
import numpy as np

W, H = 960, 540


@dataclass
class View:
    """Horizon height, and car width per unit of image height below it."""

    horizon: float
    car: float


def estimate_view(samples, width, height):
    """Estimate the horizon from pairs of cars in the same frame.

    Cars of similar size on a flat road get narrower in proportion to their
    distance below the horizon. Return None when the pairs are few or disagree.
    """
    found = []
    pairs = Counter()
    for _, tracks in samples:
        cars = []
        for z in tracks:
            l, r, y = z[0] / width, z[2] / width, z[3] / height
            shape = (z[2] - z[0]) / max(1, z[3] - z[1])
            # Skip cropped boxes and wide side views.
            if z[6] == 2 and l > 0.01 and r < 0.99 and y < 0.93 and 0.5 < shape < 1.7:
                cars.append((r - l, y, int(z[4])))
        for (w, y, i), (v, b, j) in itertools.combinations(cars, 2):
            if max(w, v) > 1.6 * min(w, v) and (w - v) * (y - b) > 0:
                found.append(((w * b - v * y) / (w - v), (w - v) / (y - b)))
                pairs[tuple(sorted((i, j)))] += 1
    if len(found) < 30 or len(pairs) < 3:
        return None
    low, horizon, high = np.percentile([h for h, _ in found], [25, 50, 75])
    if high - low > 0.06 or not 0.05 <= horizon <= 0.75:
        return None
    return View(float(horizon), float(np.median([s for _, s in found])))


@dataclass
class Stripe:
    color: str
    slope: float
    offset: float
    top: float
    bottom: float
    width: float
    pattern: str
    rows: set

    def x(self, y):
        return self.slope * y + self.offset

    def record(self):
        return {
            "pattern": self.pattern,
            "points": [
                [round(self.x(y), 6), round(y, 6)] for y in (self.top, self.bottom)
            ],
            "observed_rows": len(self.rows),
        }


def _paint(frame, tracks, top, bottom):
    """Find narrow bright runs bounded by darker pavement in each scan row."""
    h, w = frame.shape[:2]
    small = cv.resize(frame, (W, H), interpolation=cv.INTER_AREA)
    hsv = cv.cvtColor(small, cv.COLOR_BGR2HSV)
    gray = cv.cvtColor(small, cv.COLOR_BGR2GRAY)
    contrast = cv.morphologyEx(gray, cv.MORPH_TOPHAT, np.ones((1, 45), np.uint8))
    # Estimate the camera cast from the lower road. Require a narrow
    # inter-channel spread after correction and retain the yellow veto.
    sample = small[(top + bottom) // 2 : bottom : 5, ::5].reshape(-1, 3)
    median = np.median(sample, axis=0)
    correction = np.clip(median[1] - median, -65, 65)
    adjusted = cv.add(small, tuple(map(float, correction)))
    white = cv.inRange(
        cv.cvtColor(adjusted, cv.COLOR_BGR2HSV), (0, 0, 125), (179, 75, 255)
    )
    yellow = cv.inRange(hsv, (12, 66, 95), (40, 255, 255))
    white[yellow > 0] = 0
    valid = np.zeros_like(gray)
    valid[top:bottom] = 1
    for z in tracks:
        x, y, r, b = np.rint(np.array(z[:4]) * [W / w, H / h, W / w, H / h]).astype(int)
        cv.rectangle(valid, (x - 2, y - 2), (r + 2, b + 2), 0, -1)
    for color, mask in (("white", white), ("yellow", yellow)):
        mask = (mask > 0) & (contrast >= 25) & (valid > 0)
        mask[:, [0, -1]] = False
        # Reject wide transverse bars. Use centers rather than the two edges
        # of one stripe as independent votes.
        y, edges = np.nonzero(mask[::2, 1:] != mask[::2, :-1])
        left, right = edges[::2] + 1, edges[1::2] + 1
        y = y[::2] * 2
        width = right - left
        keep = (width >= 2) & (width <= 36)
        y, left, right, width = (v[keep] for v in (y, left, right, width))
        x = (left + right - 1) / 2
        a, b = np.maximum(0, left - 3), np.minimum(W - 1, right + 2)
        pavement = np.maximum(gray[y, a], gray[y, b]).astype(float)
        keep = (
            (valid[y, a] > 0)
            & (valid[y, b] > 0)
            & (gray[y, np.rint(x).astype(int)] >= pavement + 20)
        )
        yield x[keep], y[keep], width[keep], color, valid, mask


def _pattern(rows, blocked):
    # Only a visible break between two substantial runs can support a dash.
    # A vehicle covering the marking is missing evidence, never a paint gap.
    chunks = np.split(rows, np.flatnonzero(np.diff(rows) > 6) + 1)
    runs = [c for c in chunks if len(c) >= 6]
    for a, b in itertools.pairwise(runs):
        if b[0] - a[-1] >= 16 and not blocked[a[-1] : b[0] + 1].any():
            return "dashed"
    span = rows[-1] - rows[0]
    if span >= H * 0.18 and len(rows) * 2 >= span * 0.85 and len(runs) == 1:
        return "solid"
    return "unknown"


def _fit(x, y, width, color, valid, mask):
    if len(x) < 14:
        return []
    centers = np.zeros((H, W), np.uint8)
    centers[y, np.rint(x).astype(int)] = 255
    segments = cv.HoughLinesP(
        centers, 1, np.pi / 720, 11, minLineLength=28, maxLineGap=100
    )
    if segments is None:
        return []
    result = []
    for l, u, r, b in segments.reshape(-1, 4):
        if abs(b - u) < 24 or abs(r - l) > 2.8 * abs(b - u):
            continue
        m = (r - l) / (b - u)
        c = l - m * u
        # Select one center per row, then refine the seed with a least squares fit.
        for tol in (5, 3.5):
            residual = np.abs(x - (m * y + c))
            near = np.flatnonzero(residual <= tol)
            order = near[np.argsort(residual[near])]
            _, first = np.unique(y[order], return_index=True)
            idx = order[first]
            if len(idx) < 14:
                break
            rows = y[idx]
            m, c = np.polyfit(rows, x[idx], 1)
        else:
            if rows[-1] - rows[0] < H * 0.085 or len(rows) * 2 < 0.30 * np.ptp(rows):
                continue
            if np.percentile(abs(x[idx] - m * rows - c), 90) > 3:
                continue
            # Paint should not narrow substantially toward the camera.
            if np.median(width[idx[-6:]]) < 0.60 * np.median(width[idx[:6]]):
                continue
            fitted = np.clip(np.rint(m * np.arange(H) + c).astype(int), 0, W - 1)
            blocked = valid[np.arange(H), fitted] == 0
            # Test continuity against actual paint. Close stripes can merge
            # into one broad run near the horizon and lose their center votes.
            span = np.arange(rows[0], rows[-1] + 1, 2)
            visible = span[mask[span, fitted[span]]]
            if len(visible) < 0.8 * len(rows):
                continue
            result.append(
                Stripe(
                    color,
                    float(m * H / W),
                    float(c / W),
                    float(rows[0] / H),
                    float(rows[-1] / H),
                    float(np.median(width[idx]) / W),
                    _pattern(visible, blocked),
                    set(rows.tolist()),
                )
            )
    selected = []
    for s in sorted(result, key=lambda z: -len(z.rows)):
        if not any(_same(s, other) for other in selected):
            selected.append(s)
    return selected


def _same(a, b):
    lo, hi = max(a.top, b.top), min(a.bottom, b.bottom)
    return hi > lo and max(abs(a.x(y) - b.x(y)) for y in (lo, hi)) < 4 / W


def _pair(a, b):
    common = a.rows & b.rows
    if a.color != b.color or len(common) < 12 or max(common) - min(common) < 0.09 * H:
        return False
    if min(a.width, b.width) < 0.5 * max(a.width, b.width):
        return False
    width = (a.width + b.width) / 2
    # Count only rows where two centers could actually be resolved.
    common = [row for row in common if b.x(row / H) - a.x(row / H) >= 1.1 * width]
    if len(common) < 12 or max(common) - min(common) < 0.09 * H:
        return False
    far, near = [b.x(row / H) - a.x(row / H) for row in (min(common), max(common))]
    return (
        far >= 3 / W
        and 0.85 * far <= near <= 6 * far
        and 1.15 * width <= (far + near) / 2 <= 3.6 * width
        and near <= 0.07
    )


@dataclass
class Boundary:
    stripes: list
    number: int = 0
    hits: int = 1
    pattern_repeated: bool = False

    def x(self, y):
        return sum(s.x(y) for s in self.stripes) / len(self.stripes)

    @property
    def extent(self):
        return max(s.top for s in self.stripes), min(s.bottom for s in self.stripes)

    def record(self):
        color = self.stripes[0].color
        patterns = [s.pattern for s in self.stripes]
        relation = "unknown"
        if self.pattern_repeated and "unknown" not in patterns:
            if color == "yellow" and (
                (len(patterns) == 2 and "solid" in patterns) or patterns == ["dashed"]
            ):
                relation = "opposing"
            if color == "white" and (
                patterns == ["dashed"] or (len(patterns) == 2 and "solid" in patterns)
            ):
                relation = "same_direction"
        return {
            "id": self.number,
            "color": color,
            "stripes": [s.record() for s in self.stripes],
            "relation_hint": relation,
            "confirmed": self.hits >= 2,
            "pattern_repeated": self.pattern_repeated,
        }


def boundaries(frame, tracks, horizon, bottom):
    stripes = []
    for args in _paint(frame, tracks, round(horizon * H), round(bottom * H)):
        stripes.extend(_fit(*args))
    stripes.sort(key=lambda s: s.x(bottom))
    # A short central fit from merged paint must not split a supported pair.
    stripes = [
        s
        for j, s in enumerate(stripes)
        if not (
            0 < j < len(stripes) - 1
            and stripes[j - 1].color == s.color == stripes[j + 1].color
            and s.bottom < min(stripes[j - 1].bottom, stripes[j + 1].bottom)
            and _pair(stripes[j - 1], stripes[j + 1])
        )
    ]
    result = []
    i = 0
    while i < len(stripes):
        pair = i + 1 < len(stripes) and _pair(stripes[i], stripes[i + 1])
        size = 2 if pair else 1
        result.append(Boundary(stripes[i : i + size]))
        i += size
    return result


def _shift(previous, current):
    """Estimate horizontal camera movement from the upper background."""
    if previous is None:
        return 0.0
    points = cv.goodFeaturesToTrack(previous, 100, 0.02, 8)
    if points is None:
        return 0.0
    moved, ok, _ = cv.calcOpticalFlowPyrLK(previous, current, points, None)
    dx = (moved - points).reshape(-1, 2)[ok.ravel() == 1, 0]
    return float(np.median(dx) / current.shape[1]) if len(dx) >= 8 else 0.0


def _corridor(left, right, bottom, view):
    """Require boundaries to meet at the horizon, one plausible lane apart."""
    lo = max(left.extent[0], right.extent[0])
    hi = min(left.extent[1], right.extent[1])
    if hi - lo < 0.08:
        return None
    a = right.x(lo) - left.x(lo)
    b = right.x(hi) - left.x(hi)
    width = right.x(bottom) - left.x(bottom)
    if a <= 0 or b - a < 0.04:
        return None
    vanish = lo - a * (hi - lo) / (b - a)
    if abs(vanish - view.horizon) > 0.06 or not 0.12 <= left.x(vanish) <= 0.88:
        return None
    if not 1.3 <= width / (view.car * (bottom - view.horizon)) <= 2.5:
        return None
    return {
        "id": f"{left.number}-{right.number}",
        "estimated": False,
        "left": left.number,
        "right": right.number,
        "vanishing_point": [round(left.x(vanish), 6), round(vanish, 6)],
        "polygon": [
            [round(s.x(y), 6), y]
            for s, y in ((left, lo), (right, lo), (right, hi), (left, hi))
        ],
    }


def _bridge(lane, current, dx, age):
    """Translate a recent polygon using a visible side. Never extend its lifetime."""
    p, q, r, s = lane["polygon"]
    top, bottom = p[1], s[1]
    sides = {lane["left"]: (p, s), lane["right"]: (q, r)}
    anchors = []
    for mark in current:
        if mark.number not in sides:
            continue
        lo, hi = mark.extent
        if mark.hits < 2 or min(hi, bottom) - max(lo, top) < 0.04:
            return None
        anchors.extend(mark.x(y) - x for x, y in sides[mark.number])
    if not anchors or max(anchors) - min(anchors) > 0.025:
        return None
    shift = float(np.median(anchors))
    if abs(shift - dx) > 0.025 or abs(shift) > 0.08:
        return None
    polygon = [[x + shift, y] for x, y in lane["polygon"]]
    if any(not 0 <= x <= 1 for x, _ in polygon):
        return None
    # A competing stripe, even a tentative one, can indicate a new divider
    # or a failed association. Reject it anywhere along the shared span.
    for mark in current:
        if mark.number in sides:
            continue
        lo, hi = mark.extent
        ys = (max(lo, top), min(hi, bottom))
        if ys[0] > ys[1]:
            continue
        xs = np.array([mark.x(y) - shift for y in ys])
        if (xs < np.interp(ys, [top, bottom], [p[0], s[0]]) - 0.02).all():
            continue
        if (xs > np.interp(ys, [top, bottom], [q[0], r[0]]) + 0.02).all():
            continue
        return None
    return {
        **lane,
        "polygon": polygon,
        "estimated": True,
        "age_s": round(age, 6),
        "missing_ids": sorted(set(sides) - {m.number for m in current}),
    }


class LaneMap:
    def __init__(self, view=None, bottom=0.94):
        # Without a horizon estimate, report paint but never a lane.
        self.view = view
        # Start just below the horizon to leave out buildings and poles.
        self.horizon = horizon = view.horizon + 0.03 if view else 0.48
        if not 0 < horizon < bottom <= 1 or bottom - horizon < 0.15:
            raise ValueError("Invalid lane scan region")
        self.bottom = bottom
        self.previous = None
        self.time = None
        self.active = {}
        self.serial = 0
        self.recent = {}
        self.dividers = {}

    def update(self, t, frame, tracks=()):
        if self.time is not None and not 0 < t - self.time <= 0.25:
            self.active.clear()
            self.recent.clear()
            self.dividers.clear()
            self.previous = None
        upper = cv.cvtColor(
            cv.resize(frame, (480, 270))[: round(270 * self.horizon)], cv.COLOR_BGR2GRAY
        )
        dx = _shift(self.previous, upper)
        self.previous = upper
        self.time = t
        current = boundaries(frame, tracks, self.horizon, self.bottom)
        choices = []
        for k, (last, old, shift) in list(self.active.items()):
            shift += dx
            if t - last > 0.30 + 1e-9 or abs(shift) > 0.10:
                del self.active[k]
                continue
            self.active[k] = (last, old, shift)
            for i, new in enumerate(current):
                if old.stripes[0].color != new.stripes[0].color:
                    continue
                error = max(
                    abs(old.x(y) + shift - new.x(y))
                    for y in (self.horizon + 0.1, self.bottom)
                )
                if error < 0.045:
                    choices.append((error, k, i))
        used = set()
        for _, k, i in sorted(choices):
            new = current[i]
            if new.number or k in used:
                continue
            old = self.active[k][1]
            new.number = k
            used.add(k)
            if len(old.stripes) == len(new.stripes):
                new.hits = old.hits + 1
                new.pattern_repeated = [s.pattern for s in old.stripes] == [
                    s.pattern for s in new.stripes
                ]
        for mark in current:
            if not mark.number:
                self.serial += 1
                mark.number = self.serial
            self.active[mark.number] = (t, mark, 0.0)
        # A missing divider must not make its two neighbours adjacent.
        # Keep the veto independent of whether either lane can be projected.
        self.dividers = {
            k: last
            for k, last in self.dividers.items()
            if t - last <= 0.30 + 1e-9 and k in self.active
        }
        hidden = [
            old.x(self.bottom) + shift
            for k, (last, old, shift) in self.active.items()
            if last != t and k in self.dividers
        ]
        lanes = []
        for (i, l), (j, r) in itertools.combinations(enumerate(current), 2):
            if self.view is None or min(l.hits, r.hits) < 2:
                continue
            if any(l.x(self.bottom) < x < r.x(self.bottom) for x in hidden):
                continue
            lane = _corridor(l, r, self.bottom, self.view)
            if not lane:
                continue
            # Any divider in between would share the vanishing point, even a
            # tentative one. Only marks that clearly miss it can be ignored.
            x, y = lane["vanishing_point"]
            if all(abs(mark.x(y) - x) > 0.08 for mark in current[i + 1 : j]):
                lanes.append(lane)
                self.dividers[l.number] = self.dividers[r.number] = t
        observed = {lane["id"]: (t, lane, 0.0) for lane in lanes}
        for key, (last, prior, shift) in self.recent.items():
            if key in observed or t - last > 0.30 + 1e-9:
                continue
            shift += dx
            estimate = _bridge(prior, current, shift, t - last)
            if estimate is not None:
                lanes.append(estimate)
                observed[key] = (last, prior, shift)
        self.recent = observed
        assigned = {}
        for z in tracks:
            if z[6] not in (2, 5, 7):
                continue
            x = (z[0] + z[2]) / (2 * frame.shape[1])
            y = z[3] / frame.shape[0]
            matches = []
            for lane in lanes:
                p, q, r, s = lane["polygon"]
                if not p[1] <= y <= s[1]:
                    continue
                left = np.interp(y, [p[1], s[1]], [p[0], s[0]])
                right = np.interp(y, [q[1], r[1]], [q[0], r[0]])
                margin = (right - left) * (0.16 if lane["estimated"] else 0.08)
                if left + margin < x < right - margin:
                    matches.append(lane["id"])
            assigned[str(int(z[4]))] = matches[0] if len(matches) == 1 else None
        return {
            "time_s": t,
            "camera_dx": dx,
            "boundaries": [m.record() for m in current],
            "lanes": lanes,
            "vehicle_lanes": assigned,
        }
