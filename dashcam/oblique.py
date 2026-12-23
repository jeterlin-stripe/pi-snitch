"""Side-view crossing estimates from paired paint and tracked vehicle boxes."""

from collections import defaultdict
from itertools import pairwise

import cv2 as cv
import numpy as np

from .media import frames, save


def measure(im, box, yellow):
    """Fit two stripes in scan coordinates, then estimate x at the box bottom."""
    l, b, r, y = box
    h, w = im.shape[:2]
    scale = w / 1920
    top = int(max(h * 0.5, y - 0.22 * h))
    crop = im[top : min(h, int(y + (0.21 if yellow else 0.095) * h))]
    hsv = cv.cvtColor(crop, cv.COLOR_BGR2HSV)
    mask = (
        cv.inRange(hsv, (11, 42, 170), (40, 255, 255))
        if yellow
        else cv.inRange(hsv, (0, 0, 199), (179, 50, 255))
    )
    mask[: y - top, l:r] = 0
    if not yellow:
        mask[: max(0, y - top - round(0.12 * (r - l)))] = 0
    if not yellow:
        mask[:, : max(0, l - round(0.65 * (r - l)))] = 0
        mask[:, min(w, r + round(1.25 * (r - l))) :] = 0
    # Use vertical profiles across shallow dividers.
    scan = mask.T if yellow else mask
    pairs = []
    for j in range(0, len(scan), max(1, int((4 if yellow else 2) * scale))):
        edges = np.flatnonzero(np.diff(np.r_[0, scan[j] > 0, 0])).reshape(-1, 2)
        runs = [(a, b) for a, b in edges if 2 * scale <= b - a <= 28 * scale]
        for (a, b), (c, d) in pairwise(runs):
            if (
                0.28 < (b - a) / (d - c) < 3.6
                and 1 * scale <= c - b <= 3 * (b - a + d - c) / 2
            ):
                pairs.append((j, (a + b) / 2, (c + d) / 2))
    if not 8 <= len(pairs) <= 5000:
        return
    z, p, q = np.array(pairs).T
    mid = (p + q) / 2
    slopes = np.arange(-0.8, -0.08, 0.01) if yellow else np.arange(-2.5, -0.25, 0.025)
    step = 5 * scale
    votes = np.rint((mid - slopes[:, None] * z) / step).astype(int)
    bins = np.zeros((len(slopes), votes.max() + 1), int)
    np.add.at(bins, (np.arange(len(slopes))[:, None], votes), 1)
    a, j = np.unravel_index(bins.argmax(), bins.shape)
    ok = np.abs(mid - slopes[a] * z - j * step) < step
    for _ in range(2):
        if len(np.unique(z[ok])) < 8:
            return
        fit = np.polyfit(z[ok], np.column_stack([p[ok], q[ok]]), 1)
        ok = (
            np.abs(np.column_stack([p, q]) - (z[:, None] * fit[0] + fit[1])).max(axis=1)
            < step
        )
    if ok.sum() < 8:
        return
    slope, inter = fit.mean(axis=1)
    if slope > -0.08 or (not yellow and slope > -0.5):
        return
    foot = (y - top - inter) / slope if yellow else slope * (y - top) + inter
    zz = np.unique(z[ok])
    run = max(np.split(zz, np.flatnonzero(np.diff(zz) > scale * 22) + 1), key=len)
    if len(run) < (20 if yellow else 8):
        return
    if np.ptp(run) < scale * (110 if yellow else 17):
        return
    if yellow and abs(slope) > 0.55:
        return
    if not yellow and abs(slope) > 1.9:
        return
    coordinate = foot if yellow else y - top
    if max(run[0] - coordinate, coordinate - run[-1]) > scale * (145 if yellow else 60):
        return

    segments = []
    for m, c in fit.T:

        def point(z, m=m, c=c):
            return (
                (round(z), round(top + c + m * z))
                if yellow
                else (round(c + m * z), round(top + z))
            )

        segments.append([point(run[0]), point(run[-1])])
    return {
        "x": float(foot),
        "segments": segments,
        "slope": float(slope),
        "pos": float((foot - l) / (r - l)),
    }


class PairReview:
    def __init__(self):
        self.rows = defaultdict(list)

    def observe(self, t, frame, tracks):
        h, w = frame.shape[:2]
        for z in tracks:
            if z[6] not in (2, 5, 7):
                continue
            box = list(map(round, z[:4]))
            l, b, r, y = box
            if not (
                0 < l < r < w
                and h * 0.55 < y < h
                and 0 < y - b < r - l
                and r - l >= w * 0.09
            ):
                continue
            self.rows[int(z[4])].append(
                {
                    "t": t,
                    "box": box,
                    "width": w,
                    "yellow": measure(frame, box, True),
                    "white": measure(frame, box, False),
                }
            )


def continuous(rows):
    """Split on tracker loss, sudden box jumps or a resolution change."""
    part = []
    for row in rows:
        if part:
            prev = part[-1]
            l, _b, r, _y = prev["box"]
            if (
                row["t"] - prev["t"] > 0.16
                or row["width"] != prev["width"]
                or max(abs(a - c) for a, c in zip(prev["box"], row["box"]))
                > 0.4 * (r - l)
            ):
                yield part
                part = []
        part.append(row)
    if part:
        yield part


def paint_runs(rows, color):
    runs = []
    for row in rows:
        hit = row[color]
        if not hit:
            continue
        if runs:
            prev = runs[-1][-1]
            if (
                row["t"] - prev["t"] <= 0.16
                and abs(prev[color]["x"] - hit["x"]) <= row["width"] / 24
                and abs(prev[color]["slope"] - hit["slope"]) < 0.35
            ):
                runs[-1].append(row)
                continue
        runs.append([row])
    return [run for run in runs if len(run) >= 4]


def aligned(a, b):
    # Compare white line positions at a common image row.
    p, q = a["white"], b["white"]
    delta = b["box"][3] - a["box"][3]
    return (
        0.16 < b["t"] - a["t"] <= 3
        and abs(p["slope"] - q["slope"]) < 0.2
        and abs(p["x"] + delta * p["slope"] - q["x"]) < a["width"] * 0.035
    )


def crossings(rows, color):
    for part in continuous(rows):
        runs = paint_runs(part, color)
        for i, run in enumerate(runs):
            for reverse in (False, True):

                def pos(row, reverse=reverse):
                    x = row[color]["pos"]
                    return 1 - x if reverse else x

                outside = [j for j, row in enumerate(run) if pos(row) > 1.05]
                if len(outside) < 2:
                    continue
                before = outside[-1]
                inside = run[before + 1 :]
                if len(inside) < 3:
                    continue
                # Require a broad side view during the transition.
                if not any(
                    r - l > 1.8 * (y - b) for l, b, r, y in (a["box"] for a in inside)
                ):
                    continue
                end = next((j for j, a in enumerate(inside) if pos(a) < -0.05), None)
                if end is not None:
                    middle = [a for a in inside[:end] if 0.25 < pos(a) < 0.75]
                    if len(middle) >= 2:
                        yield (
                            [
                                run[before],
                                min(middle, key=lambda a: abs(pos(a) - 0.5)),
                                inside[end],
                            ],
                            False,
                        )
                elif color == "white" and i + 1 < len(runs):
                    after = runs[i + 1]
                    if (
                        aligned(run[-1], after[0])
                        and all(0.55 < pos(a) < 0.9 for a in run[-3:])
                        and all(-0.15 < pos(a) < 0.25 for a in after[:3])
                    ):
                        yield [run[before], run[-1], after[0]], True


def annotate(frame, row, color):
    im = frame.copy()
    l, b, r, y = row["box"]
    cv.rectangle(im, (l, b), (r, y), (80, 255, 100), 3)
    hit = row[color]
    for a, d in hit["segments"]:
        cv.line(im, a, d, (255, 180, 0), 4)
    cv.drawMarker(im, (round(hit["x"]), y), (0, 100, 255), cv.MARKER_CROSS, 30, 5)
    im = cv.resize(im, (960, round(960 * im.shape[0] / im.shape[1])))
    cv.rectangle(im, (0, 0), (960, 36), (15, 15, 15), -1)
    cv.putText(
        im,
        f"{row['t']:.2f}s   Double {color}   |   Blue: fitted paint   +   Orange: estimated center at box base",
        (12, 25),
        cv.FONT_HERSHEY_SIMPLEX,
        0.58,
        (255, 255, 255),
        1,
        cv.LINE_AA,
    )
    return im


def report(src, out, review, events):
    pending = defaultdict(list)
    for track, rows in review.rows.items():
        for color in ("yellow", "white"):
            for n, (samples, gap) in enumerate(crossings(rows, color), 1):
                path = out / "oblique" / f"{track}-{color}-{n}.jpg"
                save(path.with_suffix(".json"), samples)
                detail = f"Vehicle {track} · estimated from the vehicle box, wheel contact unverified."
                if gap:
                    detail += f" Paint obscured or unresolved from {samples[1]['t']:.2f} to {samples[2]['t']:.2f} s."
                events.append(
                    {
                        "kind": f"Double {color} crossing",
                        "start": samples[0]["t"],
                        "end": samples[-1]["t"],
                        "track": track,
                        "detector": "oblique",
                        "status": "manual" if gap else "candidate",
                        "detail": detail,
                        "evidence": path.relative_to(out).as_posix(),
                    }
                )
                panels = []
                for row in samples:
                    pending[row["t"]].append((path, panels, row, color))
    if pending:
        for t, frame, _ in frames(src, 10):
            for path, panels, row, color in pending.pop(t, []):
                panels.append(annotate(frame, row, color))
                if len(panels) == 3 and not cv.imwrite(str(path), np.vstack(panels)):
                    raise OSError(path)
        if pending:
            raise ValueError("Missing crossing evidence frames")
