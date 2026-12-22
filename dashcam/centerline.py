"""Conservative centerline review triggers for forward-facing, right-hand traffic."""

from collections import deque
from dataclasses import dataclass, field
from itertools import pairwise

import cv2 as cv
import numpy as np

from .vision import Maneuver


class RoadFlow:
    """Estimate vertical background displacement near each previous contact row."""

    def __init__(self):
        self.prev = None

    def update(self, frame, boxes):
        gray = cv.cvtColor(cv.resize(frame, (640, 360)), cv.COLOR_BGR2GRAY)
        mask = np.zeros_like(gray)
        mask[100:328, 30:610] = 255
        for x1, y1, x2, y2 in boxes:
            cv.rectangle(
                mask,
                (int(x1 * 640) - 5, int(y1 * 360) - 5),
                (int(x2 * 640) + 5, int(y2 * 360) + 5),
                0,
                -1,
            )
        old = self.prev
        self.prev = (gray, mask)
        if old is None:
            return None
        points = cv.goodFeaturesToTrack(old[0], 320, 0.01, 7, mask=old[1])
        if points is None:
            return None
        p = points.reshape(-1, 2)
        q, ok, error = cv.calcOpticalFlowPyrLK(old[0], gray, p, None)
        q = q.reshape(-1, 2)
        ix, iy = np.int32(q).T
        valid = (
            (ok.ravel() > 0)
            & (error.ravel() < 18)
            & (mask[iy.clip(0, 359), ix.clip(0, 639)] > 0)
        )
        if valid.sum() < 12:
            return None
        return np.column_stack((p[valid, 1], (q - p)[valid, 1])) / 360


@dataclass
class Track:
    lateral: Maneuver = field(default_factory=Maneuver)
    samples: deque = field(default_factory=deque)
    last: float = -1
    side: int = 0
    flagged: bool = False


def position(pair, box, margin, max_projection):
    """Return signed distance in half-band units and whether paint is extrapolated."""
    x1, _, x2, y = box
    (_, a), (_, b) = pair["left"]
    if not a - max_projection <= y <= b or y >= 0.98 or a >= b:
        return None

    def at(segment):
        (u, _), (v, _) = segment
        return u + (v - u) * (y - a) / (b - a)

    left, right = at(pair["left"]), at(pair["right"])
    if right <= left:
        return None
    return ((x1 + x2 - left - right) / (right - left + 2 * margin), y < a)


class Centerline:
    def __init__(
        self,
        stable=0.4,
        gap=0.25,
        margin=0.012,
        max_projection=0.16,
        direction_window=0.7,
        min_motion=0.04,
        growth=1.25,
        flow_margin=0.35,
        min_support=0.65,
    ):
        self.stable, self.gap, self.margin = stable, gap, margin
        self.projection, self.window, self.min_motion = (
            max_projection,
            direction_window,
            min_motion,
        )
        self.flow_margin = flow_margin
        self.min_support = min_support
        self.growth = growth
        self.tracks = {}

    def direction(self, state, t, side, box, flow, projected):
        y = box[3]
        height = y - box[1]
        if not side or side != state.side:
            state.samples.clear()
            state.flagged = False
        state.side = side
        if not side or height <= 0:
            return None
        samples = state.samples
        if side > 0 and (box[0] <= 0.01 or box[2] >= 0.99):
            # A cropped box no longer gives reliable size and contact motion.
            samples.clear()
            return None
        dy = upper = None
        if flow is not None and samples:
            nearby = flow[abs(flow[:, 0] - samples[-1][1]) < 0.09, 1]
            if len(nearby) >= 5:
                dy = float(np.median(nearby))
                upper = float(np.percentile(nearby, 75))
        samples.append((t, y, height, dy, projected, upper))
        while len(samples) > 2 and t - samples[1][0] >= self.window:
            samples.popleft()
        start, old_y, old_h, _, _, _ = samples[0]
        if state.flagged or t - start < self.window - 1e-6 or len(samples) < 4:
            return None
        shifts = [s[3] for s in list(samples)[1:] if s[3] is not None]
        if len(shifts) < 0.7 * (len(samples) - 1):
            return None
        background = sum(shifts) * (len(samples) - 1) / len(shifts)
        if background < -0.015:
            return None
        relative = y - old_y - background
        # Right of paint expects travel away, left expects approach.
        if side * relative < self.min_motion or (height / old_h) ** side < self.growth:
            return None
        if side * (y - old_y) < self.min_motion / 2:
            return None
        if side > 0:
            # Parked cars expand as we drive past. Require motion beyond the
            # faster local background features on multiple measured steps.
            steps = list(samples)
            supported = 0
            excess = 0.0
            for prev, cur in pairwise(steps):
                if cur[5] is None:
                    continue
                baseline = max(cur[5], cur[3] + self.flow_margin * abs(cur[3]), 0.0)
                delta = cur[1] - prev[1] - baseline
                excess += delta
                if delta > self.min_motion * 0.5 * (cur[0] - prev[0]) / self.window:
                    supported += 1
            if (
                supported < self.min_support * (len(steps) - 1)
                or excess < self.min_motion
            ):
                return None
        state.flagged = True
        return {
            "kind": "wrong_way",
            "crossing_s": start,
            "settled_s": t,
            "reason": "approaching on right" if side > 0 else "receding on left",
            "projected": any(s[4] for s in samples),
            "relative_dy": relative,
            "height_ratio": height / old_h,
            "background_dy": background,
        }

    def update(self, t, pair, boxes, motion, flow):
        if pair is None:
            self.tracks.clear()
            return []
        self.tracks = {i: s for i, s in self.tracks.items() if t - s.last <= self.gap}
        observations = {}
        for i, box in boxes.items():
            pos = position(pair, box, self.margin, self.projection)
            if pos is None:
                self.tracks.pop(i, None)
                continue
            d, projected = pos
            observations[i] = (d, projected, 1 if d > 1 else -1 if d < -1 else 0)
        events = []
        for i, (d, projected, side) in observations.items():
            state = self.tracks.setdefault(i, Track())
            state.last = t
            box = boxes[i]
            result = self.direction(state, t, side, box, flow, projected)
            if result:
                events.append((i, result))
            if projected:
                state.lateral = Maneuver()
                continue
            x = (box[0] + box[2]) / 2
            cross = state.lateral.step(t, d, x, motion, 1, self.stable, self.gap)
            if not cross or cross["uncertain"]:
                continue
            cross.update(
                kind="double_yellow_crossing",
                reason="stable change across both stripes",
            )
            events.append((i, cross))
        return events


def flag_layout(events):
    """Opposing anomalies on both sides can indicate a reversed camera or layout."""
    recent = deque()
    for event in events:
        if event["kind"] not in ("wrong_way", "wrong_side"):
            continue
        while recent and event["settled_s"] - recent[0]["settled_s"] > 8:
            recent.popleft()
        for prior in recent:
            if (
                prior["reason"] != event["reason"]
                and prior["track_id"] != event["track_id"]
                and prior["track_id"].split("-")[0] == event["track_id"].split("-")[0]
            ):
                prior["layout_uncertain"] = event["layout_uncertain"] = True
        recent.append(event)


class PartialCrossing:
    """Review a track already overlapping both stripes when paint first emerges."""

    def __init__(self, stable=0.3, gap=0.25, timeout=2.5):
        self.stable, self.gap, self.timeout = stable, gap, timeout
        self.active = {}

    def update(self, t, pair, boxes, confirmed):
        events = []
        if not pair:
            self.active.clear()
            return events
        self.active = {
            k: v
            for k, v in self.active.items()
            if k in boxes and t - v["last"] <= self.gap
        }
        for k, box in boxes.items():
            x, _, u, y = box
            if not pair["left"][0][1] <= y <= pair["left"][1][1] or u - x < 0.05:
                self.active.pop(k, None)
                continue
            left, right = [
                float(
                    np.interp(y, np.array(pair[side])[:, 1], np.array(pair[side])[:, 0])
                )
                for side in ("left", "right")
            ]
            if not 0 < right - left < 0.6 * (u - x):
                continue
            offset = ((x + u) - (left + right)) / (2 * (u - x))
            overlap = min(left - x, u - right) >= 0.08 * (u - x)
            if k not in self.active:
                self.active[k] = {
                    "start": t,
                    "first": offset,
                    "hits": 0,
                    "done": not overlap,
                    "clear": None,
                    "initial_box": box,
                    "initial_stripes": [left, right],
                }
            state = self.active[k]
            state["last"] = t
            if state["done"] or t - state["start"] > self.timeout:
                continue
            if overlap:
                state["hits"] += 1
                state["clear"] = None
                continue
            if state["hits"] < 2:
                state["done"] = True
                continue
            if (
                not confirmed
                or not (u < left or x > right)
                or abs(offset - state["first"]) < 0.2
            ):
                state["clear"] = None
                continue
            direction = "left" if u < left else "right"
            if state["clear"] is None or state["direction"] != direction:
                state.update(clear=t, direction=direction)
            if t - state["clear"] >= self.stable - 1e-6:
                state["done"] = True
                events.append(
                    (
                        k,
                        {
                            "kind": "possible_double_yellow_crossing",
                            "direction": direction,
                            "crossing_s": state["start"],
                            "settled_s": t,
                            "uncertain": True,
                            "initial_box": state["initial_box"],
                            "initial_stripes": state["initial_stripes"],
                            "reason": "box overlapped both stripes then cleared "
                            + direction
                            + "; initial side unseen",
                        },
                    )
                )
        return events


def compatible_pair(extended, standard):
    """Require both fits to agree where their measured paint spans overlap."""
    if not extended or not standard:
        return False
    low = max(p["left"][0][1] for p in (extended, standard))
    high = min(p["left"][1][1] for p in (extended, standard))
    if high - low < 0.05:
        return False
    for stripe in ("left", "right"):

        def positions(pair, side=stripe):
            (x, y), (u, v) = pair[side]
            return np.interp([low, high], [y, v], [x, u])

        if max(abs(positions(extended) - positions(standard))) > 0.025:
            return False
    return True
