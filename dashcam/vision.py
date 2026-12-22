from dataclasses import dataclass

import cv2 as cv
import numpy as np


class Road:
    def __init__(self, horizon, bottom, half_top, smoothing):
        self.top, self.bottom, self.half, self.alpha = (
            horizon,
            bottom,
            half_top,
            smoothing,
        )
        self.lines = self.prev = None

    def update(self, image):
        gray = cv.cvtColor(cv.resize(image, (640, 360)), cv.COLOR_BGR2GRAY)
        motion = 0.0
        if self.prev is not None:
            points = cv.goodFeaturesToTrack(self.prev[:180], 120, 0.02, 8)
            if points is not None:
                moved, ok, _ = cv.calcOpticalFlowPyrLK(self.prev, gray, points, None)
                dx = (moved - points).reshape(-1, 2)[ok.ravel() == 1, 0]
                if len(dx) >= 8:
                    motion = float(np.median(dx)) / 640
        self.prev = gray
        mask = np.zeros_like(gray)
        poly = np.array(
            [
                [0, self.bottom],
                [0.5 - self.half, self.top],
                [0.5 + self.half, self.top],
                [1, self.bottom],
            ]
        )
        cv.fillPoly(mask, [np.int32(poly * [640, 360])], 255)
        edges = cv.Canny(cv.GaussianBlur(gray, (5, 5), 0), 60, 150) & mask
        seg = cv.HoughLinesP(edges, 1, np.pi / 180, 25, minLineLength=32, maxLineGap=25)
        if seg is None:
            return None, motion
        sides = [[], []]
        for x, y, u, v in seg.reshape(-1, 4) / [640, 360, 640, 360]:
            if abs(v - y) < 0.055:
                continue
            slope = (u - x) / (v - y)
            intercept = x - y * slope
            foot = slope * self.bottom + intercept
            if (
                0.18 < abs(slope) < 1.9
                and 0.08 < abs(foot - 0.5) < 0.62
                and (foot - 0.5) * slope > 0
            ):
                sides[int(slope > 0)].append([slope, intercept])
        if not all(sides):
            return None, motion
        lines = np.array([np.median(side, axis=0) for side in sides])
        if self.lines is not None:
            previous = self.lines.copy()
            previous[:, 1] += motion
            if max(abs((lines - previous) @ [0.85, 1])) > 0.13:
                self.lines = lines
                return None, motion
            lines = self.alpha * lines + (1 - self.alpha) * previous
        self.lines = lines
        return lines, motion


@dataclass
class Maneuver:
    side: int = 0
    since: float = 0
    last: float = -100
    prev: float = 0
    state: str = "waiting"
    crossed: float | None = None
    landed: float | None = None
    reason: str = ""
    origin: float = 0
    flow: float = 0
    last_x: float = 0

    def step(self, t, d, x, motion, deadband, stable, gap, **unused):
        if t - self.last > gap:
            if (
                d is None
                and self.state in ("approaching", "crossing")
                and t - self.last <= gap + 0.25
            ):
                event = {
                    "crossing_s": self.crossed
                    if self.crossed is not None
                    else self.last,
                    "settled_s": t,
                    "direction": "right" if self.side < 0 else "left",
                    "uncertain": True,
                    "reason": "lost lane geometry",
                }
                self.__init__()
                return event
            self.__init__()
        if d is None:
            if self.state in ("approaching", "crossing"):
                self.reason = "lost lane geometry"
            return
        s = 1 if d > deadband else -1 if d < -deadband else 0
        result = None
        if self.state == "waiting":
            if s != self.side or not s:
                self.side, self.since = s, t
            if s and t - self.since >= stable - 1e-6:
                self.state = "stable"
                self.origin = x
                self.flow = 0
        else:
            self.flow += motion
            if s == self.side:
                self.state = "stable"
                self.crossed = self.landed = None
                self.reason = ""
                if abs(d) > 0.18:
                    self.origin = x
                    self.flow = 0
            else:
                if self.crossed is None and self.side * d <= 0:
                    frac = abs(self.prev) / (abs(self.prev) + abs(d) or 1)
                    self.crossed = self.last + frac * (t - self.last)
                if self.side * d > 0:
                    self.crossed = None
                self.state = "approaching" if self.crossed is None else "crossing"
                if not s:
                    self.landed = None
                elif self.landed is None:
                    self.landed = t
                elif t - self.landed >= stable - 1e-6:
                    if s * (x - self.origin - self.flow) < 0.012:
                        self.reason = "possible ego motion"
                    result = {
                        "crossing_s": self.crossed,
                        "settled_s": t,
                        "direction": "right" if s > 0 else "left",
                        "uncertain": bool(self.reason),
                        "reason": self.reason or "stable boundary crossing",
                    }
                    self.side, self.state, self.origin, self.flow = s, "settled", x, 0
                    self.crossed = self.landed = None
                    self.reason = ""
        self.last, self.prev, self.last_x = t, d, x
        return result
