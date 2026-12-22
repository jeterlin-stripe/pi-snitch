"""Sustained travel to the left of a double yellow divider in right-hand traffic."""

from collections import deque
from dataclasses import dataclass, field

import numpy as np

from .centerline import position


@dataclass
class Episode:
    start: float
    last: float
    samples: deque = field(default_factory=deque)
    direct: int = 0
    total: int = 0
    evidence: str = ""
    supported: float | None = None
    event: dict | None = None


class WrongSide:
    def __init__(
        self,
        min_seconds=1.0,
        min_direct=3,
        gap=0.25,
        max_projection=0.10,
        margin=0.008,
        window=0.7,
        min_relative=0.04,
        support_timeout=1.2,
    ):
        self.support_timeout = support_timeout
        self.duration = min_seconds
        self.direct = min_direct
        self.gap = gap
        self.projection = max_projection
        self.margin = margin
        self.window = window
        self.min_relative = min_relative
        self.active = {}

    def update(self, t, pair, boxes, flow):
        """Emit once and keep the same event's end time current until exit."""
        emitted = []
        if not pair:
            self.active.clear()
            return emitted
        self.active = {k: s for k, s in self.active.items() if t - s.last <= self.gap}
        for k, box in boxes.items():
            x, top, u, y = box
            # Require the bottom center plus a buffer toward the right wheel to clear paint.
            pos = position(pair, box, self.margin + 0.12 * (u - x), self.projection)
            if pos is None or pos[0] >= -1 or y <= top:
                self.active.pop(k, None)
                continue
            s = self.active.setdefault(k, Episode(t, t))
            s.last = t
            s.total += 1
            s.direct += int(not pos[1])
            samples = s.samples
            shift = None
            if flow is not None and samples:
                local = flow[abs(flow[:, 0] - samples[-1][1]) < 0.09, 1]
                if len(local) >= 5:
                    shift = float(np.median(local))
            samples.append((t, y, y - top, shift))
            while len(samples) > 2 and t - samples[1][0] >= self.window - 1e-6:
                samples.popleft()
            start, base, height, _ = samples[0]
            if t - start >= self.window - 1e-6 and len(samples) >= 4:
                dy = y - base
                ratio = (y - top) / height
                moves = [v for _, _, _, v in list(samples)[1:] if v is not None]
                if ratio > 1.18 and dy > 0.025:
                    # A growing, approaching vehicle may be ordinary opposing traffic.
                    self.active.pop(k, None)
                    continue
                if len(moves) >= 0.7 * (len(samples) - 1):
                    road = sum(moves) * (len(samples) - 1) / len(moves)
                    if road >= -0.015 and road - dy >= self.min_relative:
                        if ratio <= 1.1:
                            s.supported = t
                        if ratio <= 0.87 and dy < -0.02:
                            s.evidence = "receding relative to road"
                        elif 0.93 <= ratio <= 1.07 and abs(dy) < 0.025 and road >= 0.06:
                            s.evidence = "keeping pace against moving road"
            if (
                t - (s.supported if s.supported is not None else s.start)
                > self.support_timeout
            ):
                self.active.pop(k, None)
                continue
            if (
                not s.evidence
                or t - s.start < self.duration - 1e-6
                or s.direct < self.direct
            ):
                continue
            if s.event is None:
                s.event = {
                    "kind": "wrong_side",
                    "crossing_s": s.start,
                    "confirmed_s": t,
                    "reason": "sustained travel left of divider",
                    "direction_evidence": s.evidence,
                    "uncertain": True,
                    "side": "left",
                }
                emitted.append((k, s.event))
            s.event.update(
                settled_s=t,
                duration_s=round(t - s.start, 3),
                direct_samples=s.direct,
                projected_samples=s.total - s.direct,
                projected=s.total > s.direct,
                last_box=box,
                last_projected=pos[1],
            )
        return emitted
