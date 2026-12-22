"""Detect paired yellow paint independently of the ego-lane estimate."""

import itertools

import cv2 as cv
import numpy as np


class DoubleYellow:
    def __init__(
        self,
        horizon,
        bottom,
        hue=(12, 40),
        min_saturation=65,
        min_value=75,
        min_span=0.14,
        confirm_frames=3,
    ):
        self.top = round(horizon * 540)
        self.bottom = round(bottom * 540)
        self.low = (hue[0], min_saturation, min_value)
        self.high = (hue[1], 255, 255)
        self.span = min_span * 540
        self.required = confirm_frames
        self.last = None
        self.streak = 0

    def pairs(self, mask):
        # Two separate runs of paint with a visible gap on the same scanline.
        for y in range(self.top, self.bottom, 4):
            row = mask[y]
            edges = np.flatnonzero(row[1:] != row[:-1]) + 1
            if row[0]:
                edges = edges[1:]
            runs = [
                (int(a), int(b)) for a, b in zip(edges[::2], edges[1::2]) if b - a >= 2
            ]
            for (a, b), (c, d) in itertools.pairwise(runs):
                width = (b - a + d - c) / 2
                if (
                    width <= 50
                    and 0.5 <= (b - a) / (d - c) <= 2
                    and max(2, 0.22 * width) <= c - b <= 2.2 * width
                ):
                    yield y, (a + b) / 2, (c + d) / 2

    def find(self, frame):
        hsv = cv.cvtColor(cv.resize(frame, (960, 540)), cv.COLOR_BGR2HSV)
        mask = cv.inRange(hsv, self.low, self.high)
        chains = []
        for y, left, right in self.pairs(mask):
            # Link nearby pairs across scanlines, tolerating small paint breaks.
            best = None
            distance = float("inf")
            for chain in reversed(chains):
                py, pl, pr = chain[-1]
                delta = y - py
                if not 0 < delta <= 16:
                    continue
                error = max(abs(left - pl), abs(right - pr))
                if error <= 2.7 * delta and error < distance:
                    best, distance = chain, error
            if best is None:
                best = []
                chains.append(best)
            best.append((y, left, right))
        for chain in sorted(chains, key=len, reverse=True):
            span = chain[-1][0] - chain[0][0]
            if span < self.span or len(chain) * 4 < span * 0.75:
                continue
            y, l, r = np.array(chain).T
            # Perspective should keep both lines together toward the horizon.
            fit = np.polyfit(y, np.column_stack((l, r)), 1)
            ends = np.column_stack(([y[0], y[-1]], [1, 1])) @ fit
            far, near = ends[:, 1] - ends[:, 0]
            residual = np.abs(np.column_stack((l, r)) - (y[:, None] * fit[0] + fit[1]))
            if (
                far < 2
                or near < 0.8 * far
                or near > 6 * far
                or np.percentile(residual, 90) > max(3, 0.22 * near)
            ):
                continue
            return np.column_stack((ends / [960, 960], [y[0] / 540, y[-1] / 540]))
        return None

    def update(self, frame):
        pair = self.find(frame)
        if pair is None:
            self.last = None
            self.streak = 0
            return None
        consistent = False
        if self.last is not None:
            lo = max(self.last[0, 2], pair[0, 2])
            hi = min(self.last[1, 2], pair[1, 2])
            if hi > lo:

                def center(p):
                    return np.interp([lo, hi], p[:, 2], p[:, :2].mean(axis=1))

                consistent = max(abs(center(pair) - center(self.last))) < 0.06
        self.streak = self.streak + 1 if consistent else 1
        self.last = pair
        if self.streak < self.required:
            return None
        return {
            side: pair[:, [i, 2]].round(6).tolist()
            for i, side in enumerate(("left", "right"))
        }


def draw_pair(frame, pair):
    h, w = frame.shape[:2]
    for segment in pair.values():
        points = np.int32(np.array(segment) * [w, h])
        for color, thickness in [((0, 0, 0), 7), ((0, 240, 255), 3)]:
            cv.line(frame, *points, color, thickness, cv.LINE_AA)
    cv.putText(
        frame,
        "DOUBLE YELLOW",
        (12, 78),
        cv.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 240, 255),
        2,
        cv.LINE_AA,
    )


def draw_projection(frame, pair, row):
    """Dashed orange extension from the observed paint to the track contact row."""
    h, w = frame.shape[:2]
    for segment in pair.values():
        (x, y), (u, v) = segment
        if row >= y or v <= y:
            continue
        start = np.array([x * w, y * h])
        stop = np.array([(x + (u - x) * (row - y) / (v - y)) * w, row * h])
        n = max(1, round(np.linalg.norm(stop - start) / 14))
        step = (stop - start) / n
        for i in range(n):
            cv.line(
                frame,
                np.int32(start + i * step),
                np.int32(start + (i + 0.55) * step),
                (0, 135, 255),
                3,
                cv.LINE_AA,
            )
