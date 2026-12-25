"""Sort timeline entries into what deserves a look and what has a plain explanation.

Nothing is removed. An entry that is set aside keeps its evidence and gains a reason.
"""

import numpy as np

from .screen import MOVING, STOPPED, approach

# Closing speed in m/s above which the camera car is probably driving past a
# parked or oncoming vehicle. The estimate is rough.
PASSING = 6
# Repeated entries of one kind for one vehicle join across gaps of this length.
GAP = 1.5
# These describe where a vehicle is on the road, so standing still or being passed
# explains them. Pedestrian and wrong-side checks are never set aside here.
PLACED = {
    "Double white straddling",
    "Double white crossing",
    "Double yellow crossing",
    "Lane crossing and signal check",
    "Possible tire overlap",
    "Right turn review",
    "lane_change",
}
PASSED = "The camera car was driving past this vehicle, which was probably parked or oncoming."
STANDING = "This vehicle and the camera car were both standing still."
NO_LINE = "No painted line was confirmed under this vehicle. The camera car may have changed lanes instead."
NO_MARK = "No lane line was measured beside this vehicle, so the turn cannot be judged."
SIGNAL = "Only a signal was seen. Nothing else was flagged for this vehicle."
# Listed in a section of its own, because these are ordinary rather than explained.
LANE = "A lane change without another finding is usually legal. The signal and the line type were not confirmed."


def overlap(a, b):
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    size = lambda z: (z[2] - z[0]) * (z[3] - z[1])
    return w * h / (size(a) + size(b) - w * h)


class Scene:
    """Tracks, camera movement and paint for one recording."""

    def __init__(self, tracks, motion, paint, width):
        """`tracks` holds (time, boxes) rows, `motion` (time, image widths per second)."""
        self.times = np.array([t for t, _ in tracks])
        self.rows = [boxes for _, boxes in tracks]
        self.motion = np.array(motion, float).reshape(-1, 2)
        self.paint = paint
        self.width = width
        self.paths = {}
        for t, boxes in tracks:
            for z in boxes:
                point = (t, (z[0] + z[2]) / 2 / width, (z[2] - z[0]) / width)
                self.paths.setdefault(int(z[4]), []).append(point)

    def track(self, samples):
        """Find the shared track that best covers a detector's own boxes.

        This only looks up movement. It does not identify the vehicle.
        """
        score = {}
        for t, box in samples or ():
            if not len(self.times):
                break
            i = int(abs(self.times - t).argmin())
            if abs(self.times[i] - t) > 0.15:
                continue
            for z in self.rows[i]:
                key = int(z[4])
                score[key] = score.get(key, 0) + overlap(box, z[:4])
        if not score:
            return None
        key = max(score, key=score.get)
        return key if score[key] / len(samples) >= 0.3 else None

    def explain(self, key, start, end):
        """Return why position alone may mislead for this track, or None."""
        lo, hi = start - 0.6, end + 0.6
        camera = self.motion[(self.motion[:, 0] >= lo) & (self.motion[:, 0] <= hi), 1]
        path = np.array(self.paths.get(key, ())).reshape(-1, 3)
        path = path[(path[:, 0] >= lo) & (path[:, 0] <= hi)]
        if len(camera) < 3 or len(path) < 4:
            return None
        speed = np.median(camera)
        if speed <= STOPPED:
            # One bad box must not hide that a vehicle stood still.
            middle, size = (np.ptp(np.percentile(v, [5, 95])) for v in path.T[1:])
            limit = 0.05 * np.median(path[:, 2])
            if middle < limit and size < 2 * limit:
                return STANDING
        if speed >= MOVING and approach(path[:, 0], path[:, 2]) > PASSING:
            return PASSED
        return None

    def crossed(self, key, start, end):
        """Return whether paint passed close to the middle of this vehicle."""
        near = [
            t
            for t, lines in self.paint.get(key, ())
            if start - 1.5 <= t <= end + 1.5 and any(abs(z[0]) < 0.25 for z in lines)
        ]
        return any(b - a <= 0.55 for a, b in zip(near, near[2:]))


def judge(items, scene, vehicles):
    """Add `aside` with a reason to entries that have a plain explanation."""
    for item in items:
        if item["kind"] not in PLACED:
            continue
        label = item.get("vehicle_id")
        key = (
            vehicles[label]["shared_track"]
            if label
            else scene.track(item.get("_samples"))
        )
        start, end = item["start"], item["end"]
        reason = scene.explain(key, start, end) if key is not None else None
        kind = item["kind"]
        if not reason and kind == "lane_change":
            seen = key is not None and scene.crossed(key, start, end)
            reason = None if seen else NO_LINE
        elif not reason and kind == "Right turn review":
            reason = None if item.get("marked", True) else NO_MARK
        if reason:
            item["aside"] = reason
    # The lane change check knows neither the signal nor the line type. Other checks
    # do, so a lane change stays up for review next to one of their findings.
    findings = [
        z
        for z in items
        if "aside" not in z and z["kind"] not in ("Amber flashes", "lane_change")
    ]
    lanes = [z for z in items if "aside" not in z and z["kind"] == "lane_change"]
    for item in lanes:
        label = item.get("vehicle_id")
        if not label or not any(
            z.get("vehicle_id") == label
            and z["start"] - GAP <= item["end"]
            and item["start"] <= z["end"] + GAP
            for z in findings
        ):
            item["aside"] = LANE
    # A signal supports another finding. It says little about a vehicle alone.
    active = {z.get("vehicle_id") for z in findings}
    changed = {z.get("vehicle_id") for z in lanes} - {None}
    for item in items:
        label = item.get("vehicle_id")
        if item["kind"] == "Amber flashes" and label not in active:
            item["aside"] = LANE if label in changed else SIGNAL


def episodes(items):
    """Group repeated entries of one kind. Return indices in presentation order."""
    groups = []
    for i, item in enumerate(items):
        key = (item["kind"], item["status"], item.get("vehicle_id"), item.get("aside"))
        for group in reversed(groups):
            if group["key"] != key or item["start"] - group["end"] > GAP:
                continue
            if key[2] is None and not same_place(items[group["items"][-1]], item):
                continue
            group["items"].append(i)
            group["end"] = max(group["end"], item["end"])
            break
        else:
            groups.append(
                {"key": key, "start": item["start"], "end": item["end"], "items": [i]}
            )
    return [{k: v for k, v in g.items() if k != "key"} for g in groups]


def same_place(a, b):
    """Without a vehicle, repeats have to come from the same detector and place."""
    first, second = a.get("_samples"), b.get("_samples")
    if a["detector"] != b["detector"] or not first or not second:
        return False
    return overlap(first[-1][1], second[0][1]) >= 0.5
