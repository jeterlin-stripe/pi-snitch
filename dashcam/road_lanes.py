"""Combine the driving model's lane lines with locally measured paint."""

from collections import Counter, deque

import cv2 as cv
import numpy as np

from .lanes import H, W, _paint, relation

NAMES = ("far left", "left", "right", "far right")
LANES = ("left lane", "own lane", "right lane")
BOTTOM = 0.94


class Line:
    """One model line as image columns and meters per pixel on each 960 x 540 row."""

    def __init__(self, camera, points, spread, ahead):
        # Drop distances where the model itself is unsure by over half a meter.
        keep = (ahead > 1.5) & (ahead < 80) & (spread < 0.5)
        self.usable = keep.sum() >= 3
        if not self.usable:
            return
        side, down, far = points[keep, 0], points[keep, 1], ahead[keep]
        x, y = camera.project(side, down, far)
        edge, _ = camera.project(side + 1, down, far)
        order = np.argsort(y)
        rows = np.arange(H)
        self.top = max(camera.y + 0.03, float(y.min()))
        self.bottom = min(BOTTOM, float(y.max()))
        self.x = np.interp(rows / H, y[order], x[order])
        self.scale = np.interp(rows / H, y[order], (edge - x)[order])
        self.usable = self.bottom - self.top >= 0.08
        # Lateral position near the car, used to notice a lane change.
        self.near = float(np.interp(10, far, side))


def measure(line, paint, shift=0.0):
    """Read color and per-stripe paint cover beside one model line.

    Return the color and, for one or two stripes from left to right, which rows were
    painted and which were visible. `shift` moves the search sideways in meters, to
    check for chance matches.
    """
    column = (line.x + shift * line.scale) * W
    metre = line.scale * W
    span = np.arange(round(line.top * H), round(line.bottom * H) + 1, 2)
    # Dash gaps blur together in the distance, below 25 pixels per meter.
    clear = span[(metre[span] >= 25) & (column[span] > 3) & (column[span] < W - 4)]
    found = {}
    for xs, ys, _, color, valid, mask in paint:
        keep = (ys >= span[0]) & (ys <= span[-1])
        side = (xs[keep] - column[ys[keep]]) / metre[ys[keep]]
        ys = ys[keep]
        centers = np.arange(-0.30, 0.31, 0.03)
        stripes = []
        for _ in range(2):
            free = np.ones(len(side), bool)
            for other in stripes:
                free &= abs(side - other) > 0.09
            votes = [
                len(np.unique(ys[free & (abs(side - c) <= 0.06)])) for c in centers
            ]
            if max(votes) < 14:
                break
            near = free & (abs(side - centers[int(np.argmax(votes))]) <= 0.06)
            stripes.append(float(np.median(side[near])))
        if len(stripes) == 2:
            a, b = (set(ys[abs(side - s) <= 0.06].tolist()) for s in stripes)
            # Two stripes of one marking are close together and share rows.
            if not 0.12 <= abs(stripes[0] - stripes[1]) <= 0.45 or len(a & b) < 12:
                stripes.pop()
        if not stripes:
            continue
        # A lone stripe may drift within the search. A pair must stay separate.
        reach = 0.30 if len(stripes) == 1 else 0.10
        covers = []
        for s in sorted(stripes):
            middle = column[clear] + (s if len(stripes) == 2 else 0) * metre[clear]
            low = np.clip(np.rint(middle - reach * metre[clear]), 0, W - 1).astype(int)
            high = np.clip(np.rint(middle + reach * metre[clear]), 0, W - 1).astype(int)
            center = np.clip(np.rint(middle), 0, W - 1).astype(int)
            seen = valid[clear, center] > 0
            painted = [mask[y, a : b + 1].any() for y, a, b in zip(clear, low, high)]
            cover = np.zeros((2, H), bool)
            cover[0, clear] = seen & painted
            cover[1, clear] = seen
            covers.append(cover)
        count = sum((abs(side - s) <= 0.06).sum() for s in stripes)
        found[color] = (int(count), tuple(covers))
    if not found:
        return None
    (color, (count, covers)), *rest = sorted(found.items(), key=lambda z: -z[1][0])
    if rest and count < 3 * rest[0][1][0]:
        return None
    return color, covers


def pattern(covers, moving):
    """Tell solid from dashed paint using one second of row samples."""
    painted, seen = np.sum(covers, axis=0, dtype=int)
    rows = np.flatnonzero(painted)
    if not len(rows) or rows[-1] - rows[0] < 0.08 * H:
        return "unknown"
    # Leave out rows beyond the paint, such as the hood of the camera car.
    painted, seen = (v[rows[0] : rows[-1] + 1] for v in (painted, seen))
    if seen.sum() < 100:
        return "unknown"
    share = painted.sum() / seen.sum()
    if share >= 0.85:
        return "solid"
    # Taiwan's 4 m dashes and 6 m gaps cover 40%. They slide toward the camera, so
    # most rows must alternate. Worn or shaded solid paint fails on the same rows.
    often = seen >= 5
    if moving and 0.25 <= share <= 0.65 and often.any():
        rate = painted[often] / seen[often]
        if ((rate >= 0.1) & (rate <= 0.9)).mean() >= 0.7:
            return "dashed"
    return "unknown"


def vote(readings, moving):
    """Settle color, stripe count and pattern from one second of readings."""
    kinds = Counter((color, len(covers)) for color, covers in readings)
    if not kinds:
        return None, []
    (color, size), n = kinds.most_common(1)[0]
    if n < 5 or n < 0.7 * len(readings):
        return None, []
    same = [covers for c, covers in readings if (c, len(covers)) == (color, size)]
    return color, [pattern([c[i] for c in same], moving) for i in range(size)]


class RoadLanes:
    def __init__(self, camera):
        self.camera = camera
        self.recent = [deque() for _ in NAMES]
        self.last = [None] * len(NAMES)

    def update(self, t, frame, estimate, tracks, ahead):
        paint = list(
            _paint(frame, tracks, round((self.camera.y + 0.03) * H), round(BOTTOM * H))
        )
        lines = []
        records = []
        for i, name in enumerate(NAMES):
            line = Line(self.camera, estimate["lines"][i], estimate["spread"][i], ahead)
            prob = float(estimate["prob"][i])
            if prob < 0.5 or not line.usable:
                self.recent[i].clear()
                self.last[i] = None
                lines.append(None)
                continue
            lines.append(line)
            recent = self.recent[i]
            before = self.last[i]
            if before and (t - before[0] > 0.25 or abs(line.near - before[1]) > 0.7):
                recent.clear()
            self.last[i] = (t, line.near)
            while recent and t - recent[0][0] > 1 - 1e-6:
                recent.popleft()
            reading = measure(line, paint)
            if reading:
                recent.append((t, reading))
            moving = estimate["motion"][0] > 4
            color, patterns = vote([r for _, r in recent], moving)
            rows = np.linspace(line.top, line.bottom, 12)
            xs = np.interp(rows, np.arange(H) / H, line.x)
            records.append(
                {
                    "name": name,
                    "confidence": round(prob, 3),
                    "color": color,
                    "stripes": patterns,
                    "relation_hint": relation(color, patterns),
                    "points": [
                        [round(float(x), 5), round(float(y), 5)]
                        for x, y in zip(xs, rows)
                    ],
                }
            )
        lanes = []
        for name, left, right in zip(LANES, lines, lines[1:]):
            if left and right and 2.2 <= right.near - left.near <= 4.8:
                top, bottom = max(left.top, right.top), min(left.bottom, right.bottom)
                if bottom - top >= 0.08:
                    lanes.append((name, left, right, top, bottom))
        return {
            "time_s": t,
            "lines": records,
            "lanes": [self._lane(*lane) for lane in lanes],
            "vehicle_lanes": self._assign(frame, tracks, lanes),
            "forward_mps": round(float(estimate["motion"][0]), 2),
            "yaw_dps": round(float(np.degrees(estimate["motion"][5])), 2),
        }

    @staticmethod
    def _lane(name, left, right, top, bottom):
        rows = np.linspace(top, bottom, 12)
        sides = [np.interp(rows, np.arange(H) / H, s.x) for s in (left, right)]
        outline = [
            *zip(sides[0], rows),
            *zip(sides[1][::-1], rows[::-1]),
        ]
        return {
            "id": name,
            "width_m": round(right.near - left.near, 2),
            "polygon": [[round(float(x), 5), round(float(y), 5)] for x, y in outline],
        }

    @staticmethod
    def _assign(frame, tracks, lanes):
        height, width = frame.shape[:2]
        assigned = {}
        for z in tracks:
            if z[6] not in (2, 5, 7):
                continue
            x, y = (z[0] + z[2]) / (2 * width), z[3] / height
            row = min(H - 1, round(y * H))
            found = []
            for name, left, right, top, bottom in lanes:
                margin = 0.08 * (right.x[row] - left.x[row])
                if (
                    top <= y <= bottom
                    and left.x[row] + margin < x < right.x[row] - margin
                ):
                    found.append(name)
            assigned[str(int(z[4]))] = found[0] if len(found) == 1 else None
        return assigned


def overlay(canvas, point, label, row, tracks, size, horizon):
    """Draw on a prepared 960 x 540 canvas."""
    a, b = point([0, horizon]), point([1, horizon])
    cv.line(canvas, a, b, (150, 150, 150), 1, cv.LINE_AA)
    tint = canvas.copy()
    for lane in row["lanes"]:
        shape = np.array([point(p) for p in lane["polygon"]], np.int32)
        own = lane["id"] == "own lane"
        cv.fillPoly(tint, [shape], (230, 160, 0) if own else (190, 190, 60))
    cv.addWeighted(tint, 0.25, canvas, 0.75, 0, canvas)
    colors = {"yellow": (0, 220, 255), "white": (255, 255, 255), None: (160, 160, 160)}
    for line in row["lines"]:
        path = np.array([point(p) for p in line["points"]], np.int32)
        cv.polylines(canvas, [path], False, (30, 30, 30), 5, cv.LINE_AA)
        cv.polylines(canvas, [path], False, colors[line["color"]], 2, cv.LINE_AA)
        marks = {"solid": "S", "dashed": "D", "unknown": "?"}
        kind = "".join(marks[s] for s in line["stripes"]) or "?"
        label(f"{line['color'] or 'paint?'} {kind}", tuple(path[8]))
    for z in tracks:
        lane = row["vehicle_lanes"].get(str(int(z[4])))
        if lane:
            x, y = point([(z[0] + z[2]) / (2 * size[0]), z[3] / size[1]])
            cv.circle(canvas, (x, y), 5, (65, 245, 110), -1)
            label(f"#{int(z[4])} {lane}", (x + 6, y - 6))
