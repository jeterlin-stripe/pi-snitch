"""Choose moments worth saving, using one light detection pass.

This is meant for a small recorder. It decides what to keep, never what happened.
"""

import json
import subprocess
from collections import defaultdict, deque
from pathlib import Path

import cv2 as cv
import numpy as np
import yaml

from .lane_pass import stripes
from .lanes import _shift
from .media import frames, save, scan
from .model import Detector, checksum

PERSON, MOTORCYCLE = 0, 3
VEHICLES = (2, 3, 5, 7)
# Seconds of video to keep before and after a trigger.
BEFORE, AFTER = 6, 4
# Motion of the distant background in image widths per second. Below STOPPED the
# camera car stands still. Above MOVING it can overtake or meet parked vehicles.
STOPPED, SLOW, MOVING = 0.007, 0.03, 0.08
# Closing speed, in m/s, that vehicles going the same way rarely reach.
CLOSING = 5
# A vehicle has to stay on a line for about this many seconds, in this share of
# the samples.
LINE, SHARE = 1.0, 0.7
# How far a vehicle has to move sideways, in its own widths.
ASIDE = 1.0
# Movement of a vehicle relative to a person, in person heights per second. Less
# is somebody standing beside a parked vehicle.
RELATIVE = 0.5
# A vehicle passes a person within this many meters to the side, for a person
# 1.7 m tall. LEVEL and BEYOND are differences between where both touch the road,
# in person heights, while beside the person and after the pass.
NEAR, PERSON_HEIGHT = 3.0, 1.7
LEVEL, BEYOND = 0.15, 0.4
# Seconds a vehicle has to get from beside the person to beyond.
PASS = 2.5
# Sideways speed in m/s from which a person walks in a clear direction.
WALKING = 0.5
# Boxes are fractions of the image size, which is this much wider than high.
ASPECT = 16 / 9
# Detector input height and width. It covers this part of a 16:9 frame, from TOP
# downward, which leaves out most of the sky and the hood.
SIZE = (416, 960)
TOP = 0.2


def riding(person, boxes):
    """Tell riders from pedestrians by how much of them a motorcycle covers."""
    _, _, l, b, r, y = person
    for _, kind, a, c, d, z in boxes:
        across, down = min(r, d) - max(l, a), min(y, z) - max(b, c)
        covered = max(across, 0) * max(down, 0)
        if kind == MOTORCYCLE and covered > 0.2 * (r - l) * (y - b):
            return True
    return False


def approach(times, widths):
    """Estimate how fast a vehicle comes closer, in m/s.

    Assumes a vehicle 1.8 m wide and a focal length of 0.65 image widths, so
    this is a rough figure. Distance is proportional to one over the width.
    """
    return -np.polyfit(times - times[0], 1 / widths, 1)[0] * 1.8 * 0.65


class Screen:
    """Turn tracked boxes into triggers. Boxes are fractions of image size."""

    def __init__(self, center=0.5):
        self.center = center
        self.turned = 0.0
        self.places = defaultdict(deque)
        self.walkers = defaultdict(deque)
        self.pairs = defaultdict(deque)
        self.beside = {}
        self.held = defaultdict(deque)
        self.motion = deque()

    def update(self, t, boxes, turn=0.0, paint=None, motion=None):
        """Return (reason, track) pairs for one sample.

        `boxes` holds (id, class, left, top, right, bottom). `turn` is the shift
        of the distant background since the last sample, as a fraction of image
        width. `paint` maps tracks to line positions below each vehicle, in
        vehicle widths from its middle. `motion` is how fast the background moves,
        in image widths per second, or None if unknown.
        """
        self.turned += turn
        if motion is not None:
            self.motion.append((t, motion))
        while self.motion and t - self.motion[0][0] > 1.05:
            self.motion.popleft()
        moving = np.median([m for _, m in self.motion]) if self.motion else None
        # A box cut off by the frame edge appears to slide sideways.
        vehicles = [
            z
            for z in boxes
            if z[1] in VEHICLES and z[2] > 0.01 and z[4] < 0.99 and z[4] - z[2] >= 0.04
        ]
        people = [
            z
            for z in boxes
            if z[1] == PERSON and z[5] - z[3] >= 0.05 and not riding(z, boxes)
        ]
        for z in people:
            self.walkers[z[0]].append((t, z))
        sideways, online, parked, going = set(), set(), set(), set()
        for key, _, l, _, r, _ in vehicles:
            line = min((abs(p) for p in (paint or {}).get(key, ())), default=9)
            past = self.places[key]
            past.append((t, (l + r) / 2, r - l, self.turned, line))
            while t - past[0][0] > 3:
                past.popleft()
            recent = np.array([z for z in past if t - z[0] <= LINE + 0.05])
            # Only seems to come closer because the camera car drives toward it.
            if (
                moving is not None
                and moving >= MOVING
                and len(recent) >= 3
                and approach(recent[:, 0], recent[:, 2]) > CLOSING
            ):
                parked.add(key)
            if (np.ptp(recent[:, 1:3], axis=0) >= (0.1 * (r - l), 0.2 * (r - l))).any():
                going.add(key)
            if self._sideways(np.array(past)):
                sideways.add(key)
            lasting = t - recent[0, 0] >= LINE - 0.15 and len(recent) >= 5
            if lasting and np.mean(recent[:, 4] < 0.25) >= SHARE:
                online.add(key)
        near = self._near(t, people, vehicles)
        found = [("sideways", k) for k in self._held("sideways", sideways, t, 2)]
        found += [("on a line", k) for k in sorted(online)]
        found += [("near a person", k) for k in self._held("near", near, t)]
        # While the camera car stands still, others cross its view all the time.
        # What matters then is who drives along a line or past somebody.
        if moving is not None and moving <= STOPPED:
            found = [("on a line", k) for k in sorted(online & going)]
        found = [z for z in found if z[1] not in parked]
        if moving is not None and moving <= SLOW:
            passed = self._passed(t, vehicles)
            found += [
                ("drives past a person", k) for k in self._held("passed", passed, t)
            ]
        for store in (self.places, self.walkers, self.pairs):
            for key in [k for k, v in store.items() if t - v[-1][0] > 3]:
                del store[key]
        for key in [k for k, v in self.held.items() if t - v[-1] > 3]:
            del self.held[key]
        for key in [k for k, v in self.beside.items() if t - v[0] > PASS]:
            del self.beside[key]
        return found

    def _held(self, reason, keys, t, count=3):
        """Return the keys that were present in `count` samples within 0.55 s."""
        found = []
        for key in sorted(keys):
            past = self.held[reason, key]
            past.append(t)
            while t - past[0] > 0.55:
                past.popleft()
            if len(past) >= count:
                found.append(key)
        return found

    def _near(self, t, people, vehicles):
        """Return vehicles close to a person, unless both keep their places."""
        found = set()
        for person, _, l, b, r, y in people:
            size = y - b
            for key, _, a, _, c, z in vehicles:
                past = self.pairs[key, person]
                across = ((a + c) - (l + r)) / 2 / size * ASPECT
                past.append((t, across, (z - y) / size))
                while t - past[0][0] > 1.05:
                    past.popleft()
                # Near in depth, judged by where both touch the road.
                if abs(z - y) >= 0.5 * size or max(a - r, l - c, 0) >= 1.5 * size:
                    continue
                if len(past) >= 3:
                    times, *place = np.array(past).T
                    speed = [np.polyfit(times - t, v, 1)[0] for v in place]
                    if np.hypot(*speed) >= RELATIVE:
                        found.add(key)
        return found

    def _passed(self, t, vehicles):
        """Return vehicles that have just driven past a person.

        Their lower edge was level with the person's feet and is now clearly
        beyond. Vehicles that pass behind somebody walking away do not count.
        """
        found = set()
        for person, past in self.walkers.items():
            seen, (_, _, l, b, r, y) = past[-1]
            if t - seen > 0.55:
                continue
            size, x = y - b, (l + r) / 2
            meter = size / PERSON_HEIGHT / ASPECT
            steps = [(u - t, (z[2] + z[4]) / 2) for u, z in past if t - u <= 1.05]
            speed = np.polyfit(*np.array(steps).T, 1)[0] if len(steps) >= 3 else 0
            if abs(speed) < WALKING * meter:
                speed = 0
            for key, _, a, _, c, z in vehicles:
                gap = max(a - x, x - c, 0)
                if abs(z - y) > LEVEL * size or gap > NEAR * meter:
                    continue
                if ((a + c) / 2 - x) * speed >= 0:
                    self.beside[key, person] = (t, y, size)
        for key, _, _, _, _, z in vehicles:
            for (other, _), (_, y, size) in self.beside.items():
                if other == key and abs(z - y) >= BEYOND * size:
                    found.add(key)
        return found

    def _sideways(self, past):
        """Position in vehicle widths does not change with distance alone."""
        # Without paint under the vehicle it cannot have moved across a line.
        if len(past) < 6 or (past[:, 4] < 0.5).sum() < 3:
            return False
        _, x, width, turned, _ = past.T
        # Undo turning of the camera car, which moves the whole view.
        place = (x + turned[-1] - turned - self.center) / width
        # Medians of three keep one bad box from counting as movement.
        smooth = np.median(np.stack([place[:-2], place[1:-1], place[2:]]), axis=0)
        moved = abs(smooth[-1] - smooth[:-3])
        # Passing a parked or oncoming vehicle reveals its side, which looks like
        # sideways movement. It also changes size quickly.
        ratio = width[-1] / width[1:-4]
        similar = (ratio <= 1.5) & (ratio >= 1 / 1.5)
        return bool(((moved >= ASIDE) & similar).any())


def segments(times, end):
    """Merge the kept intervals around trigger times."""
    kept = []
    for t in times:
        a, b = max(0, t - BEFORE), min(end, t + AFTER)
        if kept and a <= kept[-1][1]:
            kept[-1][1] = max(kept[-1][1], b)
        else:
            kept.append([a, b])
    return kept


def background(previous, current, boxes):
    """Measure how far the distant background moved, as a fraction of image width.

    Both images show the upper part of the frame, 480 pixels wide.
    """
    if previous is None:
        return None
    mask = np.full(previous.shape, 255, np.uint8)
    for _, _, l, b, r, y in boxes:
        l, b, r, y = (int(v * n) for v, n in zip((l, b, r, y), (480, 270, 480, 270)))
        mask[max(b - 4, 0) : max(y + 4, 0), max(l - 4, 0) : max(r + 4, 0)] = 0
    points = cv.goodFeaturesToTrack(previous, 150, 0.01, 8, mask=mask)
    if points is None or len(points) < 10:
        return None
    moved, ok, _ = cv.calcOpticalFlowPyrLK(previous, current, points, None)
    far = np.linalg.norm((moved - points).reshape(-1, 2), axis=1)[ok.ravel() == 1]
    # Slightly above the median, since clouds and dirt on the glass stay put.
    return float(np.percentile(far, 60)) / 480 if len(far) >= 10 else None


class Watcher:
    """Detect, track and screen one frame at a time."""

    def __init__(self, center=0.5, weights=None):
        cfg = yaml.safe_load(Path("configs/baseline.yaml").read_text())
        self.model = Detector(cfg)
        if weights:
            self.model.net = converted(Path(weights), cfg["sha256"])
        self.center = center
        self.reset()

    def reset(self):
        self.model.reset()
        self.screen = Screen(self.center)
        self.previous = None
        self.time = None

    def step(self, t, frame):
        """Return the triggers and normalized boxes for one BGR frame."""
        h, w = frame.shape[:2]
        top = round(TOP * h)
        band = frame[top : top + round(w * SIZE[0] / SIZE[1])]
        found = self.model.net.predict(
            np.ascontiguousarray(band),
            device="cpu",
            # People at a crossing are too small for the baseline size.
            imgsz=SIZE,
            rect=True,
            conf=0.1,
            classes=[PERSON, *VEHICLES],
            verbose=False,
            save=False,
        )[0]
        boxes = []
        paint = {}
        gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
        for l, b, r, y, key, _, kind, _ in self.model.track(found.boxes.cpu().numpy()):
            b, y = b + top, y + top
            boxes.append((int(key), int(kind), l / w, b / h, r / w, y / h))
            box = [round(v) for v in np.clip([l, b, r, y], 0, [w, h, w, h])]
            if kind in VEHICLES and r - l >= 0.04 * w and box[3] > box[1]:
                paint[int(key)] = [line[0] for line in stripes(gray, box)]
        distant = cv.resize(gray, (480, 270))[:130]
        turn = _shift(self.previous, distant)
        motion = background(self.previous, distant, boxes)
        if motion is not None:
            motion /= t - self.time
        self.previous, self.time = distant, t
        return self.screen.update(t, boxes, turn, paint, motion), boxes


def converted(folder, source):
    """Load a converted model after checking it against its own record."""
    from ultralytics import YOLO

    record = folder / "converted.json"
    if not record.is_file():
        raise FileNotFoundError(
            f"Convert the detector before using {folder}: python -m tools.convert_ncnn"
        )
    data = json.loads(record.read_text())
    if data["size"] != list(SIZE):
        raise ValueError("Convert the detector again: its image size has changed")
    if data["source_sha256"] != source or any(
        checksum(folder / name) != value for name, value in data["files"].items()
    ):
        raise ValueError("Converted model checksum mismatch")
    return YOLO(str(folder), task="detect")


def watch(src, hz, center, weights=None):
    """Yield the time, triggers and normalized boxes from one detector pass."""
    watcher = Watcher(center, weights)
    for t, frame, _ in frames(src, hz):
        yield t, *watcher.step(t, frame)


def run(src, out, hz=10, center=0.5, weights=None):
    src = src.expanduser().resolve()
    if not src.is_file():
        raise ValueError("Choose one local video file")
    if not 4 <= hz <= 30 or not 0 < center < 1:
        raise ValueError("Use 4 to 30 samples per second and a center between 0 and 1")
    out = out.expanduser()
    out.mkdir(parents=True, exist_ok=False)
    digest = checksum(src)
    end = scan(src)["duration"]
    triggers = []
    for t, reasons, _ in watch(src, hz, center, weights):
        for reason, key in reasons:
            triggers.append({"time_s": round(t, 3), "reason": reason, "track": key})
    clips = []
    for i, (a, b) in enumerate(segments([z["time_s"] for z in triggers], end), 1):
        path = out / f"clip-{i:03d}{src.suffix.lower()}"
        # Copy the original picture without audio or re-encoding. The copy starts
        # at the last keyframe before the requested time.
        subprocess.run(
            [
                *("ffmpeg", "-nostdin", "-v", "error", "-ss", str(a), "-i", str(src)),
                *("-t", str(b - a), "-map", "0:V:0", "-c", "copy", str(path)),
            ],
            check=True,
        )
        inside = [z for z in triggers if a <= z["time_s"] <= b]
        clips.append(
            {
                "file": path.name,
                "sha256": checksum(path),
                "bytes": path.stat().st_size,
                "start_s": round(a, 3),
                "end_s": round(b, 3),
                "reasons": sorted({z["reason"] for z in inside}),
                "vehicles": len({z["track"] for z in inside}),
            }
        )
    kept = sum(c["end_s"] - c["start_s"] for c in clips)
    save(
        out / "screen.json",
        {
            "source_sha256": digest,
            "duration_s": round(end, 3),
            "kept_s": round(kept, 3),
            "samples_per_second": hz,
            "center": center,
            "clips": clips,
            "triggers": triggers,
        },
    )
    print(f"Kept {kept:.0f} of {end:.0f} s in {len(clips)} clips · {out}")
