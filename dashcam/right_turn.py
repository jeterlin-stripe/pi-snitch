"""Review cues for a right turn across a possible outer lane."""

import itertools

import cv2 as cv
import numpy as np

from .lane_pass import stripes


def right_mark(im, box):
    """Narrow, bright, neutral stripe on the ground to the right of the car."""
    l, _, r, y = box
    w = r - l
    if w < 60 or l <= 0 or r >= im.shape[1] - 1 or y >= im.shape[0] - 1:
        return None
    gray = cv.cvtColor(im, cv.COLOR_BGR2GRAY)
    # Scan a second window when the car is still a whole lane away.
    # Keep lane_pass.stripes and its vehicle-width scale unchanged.
    fallback = None
    for dx in (0, round(1.4 * w)):
        fits = stripes(gray, (l + dx, box[1], r + dx, y))
        for mark in _boundaries(im, box, fits, dx):
            if fallback is None:
                fallback = mark
            if left_divider(im, box, mark) is not None:
                return mark
    return fallback


def _boundaries(im, box, fits, dx):
    l, _, r, y = box
    w = r - l
    for shift, slope, width, lo, hi, support in sorted(fits, key=lambda v: -v[-1]):
        shift += dx / w
        if not (
            0.55 < shift < 2.7
            and abs(slope) < 2
            and width < 0.17
            and support > 0.24
            and lo < 0.27
        ):
            continue
        dy = np.arange(round(w * lo), round(w * hi) + 1)
        x0 = (l + r) / 2 + shift * w
        xs = np.rint(x0 + dy * slope).astype(int)
        if (
            not len(xs)
            or min(xs) < 0
            or max(xs) >= im.shape[1]
            or max(dy) + y >= im.shape[0]
        ):
            continue
        colors = im[y + dy, xs]
        if ((np.ptp(colors, axis=1) < 50) & (colors.min(axis=1) > 120)).mean() < 0.6:
            continue
        yield [
            int(xs[0]),
            int(y + dy[0]),
            int(xs[-1]),
            int(y + dy[-1]),
            float(shift),
            float(slope),
        ]


def relative_motion(previous, current, old_box, box):
    """Return median horizontal car and background flows as frame-width fractions."""
    h, w = previous.shape
    pts = cv.goodFeaturesToTrack(previous, 900, 0.008, 7)
    if pts is None:
        return None
    dst, status, err = cv.calcOpticalFlowPyrLK(
        previous, current, pts, None, winSize=(25, 25), maxLevel=4
    )
    good = (status[:, 0] == 1) & (err[:, 0] < 24)
    p = pts[good, 0]
    q = dst[good, 0]

    def inside(points, rect):
        x, y, r, b = rect
        return (
            (points[:, 0] > x)
            & (points[:, 0] < r)
            & (points[:, 1] > y)
            & (points[:, 1] < b)
        )

    car = inside(p, old_box) & inside(q, box)
    bg = ~inside(p, old_box) & ~inside(q, box) & (p[:, 1] < h * 0.4)
    if car.sum() < 12 or bg.sum() < 30:
        return None
    flow = (q[:, 0] - p[:, 0]) / w
    return [float(np.median(flow[car])), float(np.median(flow[bg]))]


def strongest(rows, predicate, compatible):
    best = []
    run = []
    for row in rows:
        if not predicate(row):
            run = []
            continue
        if run and (row["t"] - run[-1]["t"] > 0.16 or not compatible(run[-1], row)):
            run = []
        run.append(row)
        if len(run) > len(best):
            best = run.copy()
    return best


def position(row):
    """Project both fitted lines to the box base. Positive offset is toward cyan."""
    if row.get("edge") is None or row.get("mark") is None or "box" not in row:
        return None
    left, _, right, base = row["box"]
    w = right - left
    shift = row["mark"][4]
    width = row["edge"][4]
    delta = width - shift
    center = (left + right) / 2
    return {
        "divider_x": round(center - w * delta, 1),
        "center_x": center,
        "boundary_x": round(center + w * shift, 1),
        "offset": round(delta / width, 4),
        "projection_px": row["edge"][1] - base,
        "state": "left"
        if delta < -0.55
        else "between"
        if delta > 0.55 and shift > 0.55
        else "overlap",
    }


def movement_runs(rows):
    """List qualifying rightward flow runs in presentation order."""
    runs = []
    run = []
    for row in rows:
        flow = row["flow"]
        if flow is None or flow[0] - flow[1] <= 0.02:
            run = []
            continue
        if not run or row["t"] - run[-1]["t"] > 0.16:
            run = []
            runs.append(run)
        run.append(row)
    return [
        part
        for part in runs
        if len(part) >= 4 and sum(v["flow"][0] - v["flow"][1] for v in part) >= 0.18
    ]


def trajectory(rows, sweep):
    """Only suggest review when the car moves from left into the lane during the same run."""
    start = sweep[0]["t"]
    prior = [r for r in rows if start - 0.41 <= r["t"] < start]
    path = prior + sweep
    result = {
        "candidate": False,
        "reason": "Lane observations are missing or inconsistent around rightward motion.",
    }
    if len(prior) < 3:
        return result
    for i, row in enumerate(path):
        point = position(row)
        if point is None or (i and row["t"] - path[i - 1]["t"] > 0.16):
            return result
        if i:
            prev = path[i - 1]
            if (
                any(abs(row[k][5] - prev[k][5]) > 0.35 for k in ("mark", "edge"))
                or abs(row["edge"][4] - prev["edge"][4]) > 0.25
            ):
                return result
        if i <= len(prior) and point["state"] != "left":
            return {
                "candidate": False,
                "reason": "Car box not consistently left of divider through movement onset.",
            }
    points = [position(r) for r in sweep]
    offsets = [p["offset"] for p in points]
    if (
        all(p["state"] == "between" for p in points[-2:])
        and any(p["state"] == "overlap" for p in points)
        and all(b - a <= 0.35 and b - a >= -0.1 for a, b in itertools.pairwise(offsets))
    ):
        return {
            "candidate": True,
            "reason": "Projected car box moves from left of divider into the lane during rightward motion. Verify turn and lane usability.",
        }
    return {
        "candidate": False,
        "reason": "No continuous entry into the outer lane observed.",
    }


def assess(rows):
    runs = movement_runs(rows)
    if not runs:
        return {"status": "No sustained rightward motion verified", "candidate": False}
    sweep = runs[0]
    t = sweep[0]["t"]
    approach = []
    last = t
    for row in reversed(rows):
        if row["t"] >= t:
            continue
        if last - row["t"] > 0.16 or t - row["t"] > 5:
            break
        approach.append(row)
        last = row["t"]
    line = strongest(
        approach[::-1],
        lambda v: v["mark"] is not None,
        lambda a, b: (
            abs(a["mark"][4] - b["mark"][4]) < 0.18
            and abs(a["mark"][5] - b["mark"][5]) < 0.35
        ),
    )
    result = {
        "motion": [t, sweep[-1]["t"]],
    }
    if len(line) >= 5 and line[-1]["t"] - line[0]["t"] >= 0.39:
        paired = strongest(
            line,
            lambda v: v.get("edge") is not None,
            lambda a, b: (
                abs(a["edge"][4] - b["edge"][4]) < 0.25
                and abs(a["edge"][5] - b["edge"][5]) < 0.4
            ),
        )
        if len(paired) >= 4:
            result["paired"] = [paired[0]["t"], paired[-1]["t"]]
            result["median_width"] = float(np.median([v["edge"][4] for v in paired]))
        result.update(
            marking=[line[0]["t"], line[-1]["t"]],
        )
    result["motion_runs"] = [[part[0]["t"], part[-1]["t"]] for part in runs]
    result.update(trajectory(rows, sweep))
    result["status"] = (
        "Review candidate. " if result["candidate"] else "Unresolved. "
    ) + result["reason"]
    return result


def left_divider(im, box, mark):
    """Fit a stripe left of the cyan boundary, allowing occlusion near the car."""
    l, _, r, y = box
    w = r - l
    cyan = (l + r) / 2 + mark[4] * w
    road = im[y : min(im.shape[0], y + 2 * w), : int(cyan)]
    if not road.size:
        return None
    mask = (road.min(axis=2) > 120) & (np.ptp(road, axis=2) < 50)
    points = []
    for j, row in enumerate(mask):
        for a, b in np.flatnonzero(np.diff(np.r_[0, row, 0])).reshape(-1, 2):
            if a > 0 and b < len(row) and 0.05 * w <= b - a <= 0.24 * w:
                points.append(((a + b) / 2, j))
    if len(points) < 0.5 * w:
        return None
    x, dy = np.array(points).T
    # Perspective makes the gap widen toward the camera. Vote for the
    # separation at the car's bottom row using stripe centers, not edges.
    slopes = np.arange(-2.5, min(mark[5], 1.5), 0.025)
    separation = (cyan - x + slopes[:, None] * dy) / w
    bins = np.rint(separation / 0.05).astype(int)
    hist = np.zeros((len(slopes), 60), int)
    np.add.at(hist, (np.arange(len(slopes))[:, None], np.clip(bins, 0, 59)), 1)
    hist[:, :12] = 0
    hist[:, 57:] = 0
    p, q = np.unravel_index(hist.argmax(), hist.shape)
    if hist[p, q] < 0.3 * w:
        return None
    keep = abs(separation[p] - 0.05 * q) < 0.045
    for _ in range(2):
        if keep.sum() < 0.45 * w or np.ptp(dy[keep]) < 0.55 * w:
            return None
        slope, origin = np.polyfit(dy[keep], x[keep], 1)
        keep = abs(x - origin - slope * dy) < 0.035 * w
    if (
        keep.sum() < 0.45 * w
        or slope >= mark[5]
        or not 0.55 < (cyan - origin) / w < 2.85
    ):
        return None
    rows = np.unique(dy[keep])
    visible = max(np.split(rows, np.flatnonzero(np.diff(rows) > 0.06 * w) + 1), key=len)
    if len(visible) < 0.4 * w:
        return None
    start, end = visible[0], visible[-1]
    if start > 0.95 * w or end - start > len(visible) * 1.7:
        return None
    return [
        round(origin + slope * start),
        int(y + start),
        round(origin + slope * end),
        int(y + end),
        float((cyan - origin) / w),
        float(slope),
    ]
