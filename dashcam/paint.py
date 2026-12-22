"""Supplementary crossing geometry in source pixels."""

from itertools import pairwise

import cv2 as cv
import numpy as np

from .wheel import runs


def foot(box):
    a, _, b, y = box
    return np.array([(a + b) / 2, y])


def axis(angle):
    a = np.deg2rad(angle)
    return np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])


def search(gray, box, blocked=None):
    """Sample oblique profiles around the feet, normalized by person height."""
    height = box[3] - box[1]
    origin = foot(box)
    if height < 40 or box[3] >= gray.shape[0] - 2:
        return None
    step = height / 80
    best = None
    score = 0
    grid = np.array(np.meshgrid(np.arange(-336, 337), np.arange(-12, 29, 2))).transpose(
        1, 2, 0
    )
    for angle in (0, -10, 10, -20, 20, -30, 30, -45, 45, -60, 60, -75, 75, 90):
        rotation = axis(angle)
        coords = (origin + step * (grid @ rotation)).astype(np.float32)
        raw = cv.remap(
            gray, coords, None, cv.INTER_LINEAR, borderMode=cv.BORDER_CONSTANT
        )
        if blocked is not None:
            raw[cv.remap(blocked, coords, None, cv.INTER_NEAREST) > 0] = 0
        smooth = cv.morphologyEx(raw, cv.MORPH_CLOSE, np.ones((1, 5), np.uint8))
        valid = smooth[smooth > 0]
        if len(valid) < 1200:
            continue
        low, high = np.percentile(valid, [30, 92])
        if high - low < 20:
            continue
        threshold = low + max(16, 0.47 * (high - low))
        chains = []
        for i, row in enumerate(smooth):
            marks = [
                (a, b)
                for a, b in runs(row > threshold)
                if 10 <= b - a <= 42 and a > 5 and b < len(row) - 5
            ]
            for j in range(len(marks) - 3):
                group = np.array(marks[j : j + 4])
                widths = group[:, 1] - group[:, 0]
                centers = group.mean(axis=1)
                pitches = np.diff(centers)
                pitch = pitches.mean()
                if max(pitches) > min(pitches) * 1.24 or max(widths) > 1.55 * min(
                    widths
                ):
                    continue
                if (
                    not 1.8 < pitch / widths.mean() < 3.85
                    or not centers[0] - pitch <= 336 <= centers[-1] + pitch
                ):
                    continue
                if any(
                    np.mean(row[b:a] == 0) > 0.25 for (_, b), (a, _) in pairwise(group)
                ):
                    continue
                match = next(
                    (
                        c
                        for c in chains
                        if i - c[-1][0] == 1
                        and max(abs(c[-1][1].mean(axis=1) - centers)) < 0.2 * pitch
                    ),
                    None,
                )
                if match is None:
                    match = []
                    chains.append(match)
                match.append((i, group))
        for chain in chains:
            if len(chain) < 4:
                continue
            idx, group = chain[len(chain) // 2]
            rank = len(chain) - abs(idx - 6) * 0.15 - abs(angle) * 0.005
            if rank <= score:
                continue
            score = rank
            uv = np.stack((group - 336, np.full_like(group, 2 * idx - 12)), axis=-1)
            segments = origin + step * (uv @ rotation)
            best = {
                "segments": segments.tolist(),
                "angle": angle,
                "extent": [
                    float((2 * k - 12) * step) for k in (chain[0][0], chain[-1][0])
                ],
                "source": "adaptive",
                "age": 0,
            }
    return best


def geometry(p):
    if p.get("paint"):
        return p["paint"]
    if not p.get("bars"):
        return None
    return {
        "segments": [[[a, y], [b, y]] for a, b, y in p["bars"]],
        "angle": 0,
        "extent": [y - p["box"][3] for y in p["band"]],
        "source": "direct",
        "age": 0,
    }


def propagate(prev, gray, prior, person, mask, elapsed):
    """Carry paint through a short partial occlusion with round-trip optical flow."""
    geo = geometry(prior)
    if not geo or elapsed <= 0 or elapsed > 0.16 or geo["age"] + elapsed > 0.401:
        return None
    pts = np.float32(geo["segments"])
    centers = pts.mean(axis=1)
    pitch = float(np.linalg.norm(np.diff(centers, axis=0), axis=1).mean())
    region = np.zeros_like(prev)
    for a, b in pts:
        cv.line(
            region,
            tuple(a.astype(int)),
            tuple(b.astype(int)),
            255,
            max(10, int(pitch * 0.55)),
        )
    src = cv.goodFeaturesToTrack(prev, 100, 0.01, 5, mask=region)
    if src is None or len(src) < 5:
        return None
    dst, status, _ = cv.calcOpticalFlowPyrLK(prev, gray, src, None)
    rev, back, _ = cv.calcOpticalFlowPyrLK(gray, prev, dst, None)
    ok = ((status * back).ravel() > 0) & (
        np.linalg.norm(src - rev, axis=2).ravel() < 1.8
    )
    if ok.sum() < 5:
        return None
    mat, inliers = cv.estimateAffinePartial2D(src[ok], dst[ok], ransacReprojThreshold=3)
    if mat is None or inliers.sum() < 5:
        return None
    support = src[ok].reshape(-1, 2)[inliers.ravel() > 0]
    if np.ptp(support @ axis(geo["angle"])[0]) < pitch:
        return None
    scale = np.linalg.norm(mat[:, 0])
    angle = float(geo["angle"] + np.degrees(np.arctan2(mat[1, 0], mat[0, 0])))
    if not 0.82 < scale < 1.22 or abs(angle - geo["angle"]) > 12:
        return None
    new = cv.transform(pts, mat)
    normal = axis(angle)[1]
    shift = (mat[:, :2] @ foot(prior["box"]) + mat[:, 2] - foot(person["box"])) @ normal
    extent = np.array(geo["extent"]) * scale + shift
    if extent[0] > 0.65 * pitch or extent[1] < -0.65 * pitch:
        return None
    # Require two distinct paint centers still brighter than their adjacent gaps.
    visible = []
    for idx, (a, b) in enumerate(new):
        line = (a + b) / 2 + np.linspace(-1, 1, 21)[:, None] * (b - a)
        x, y = np.rint(line).astype(int).T
        valid = (x >= 0) & (x < gray.shape[1]) & (y >= 0) & (y < gray.shape[0])
        if not valid.all():
            continue
        profile = gray[y, x].astype(float)
        if mask[y[7:14], x[7:14]].any():
            continue
        if (
            np.median(profile[7:14])
            - max(np.median(profile[:4]), np.median(profile[-4:]))
            >= 15
        ):
            visible.append(idx)
    if len(visible) < 2:
        return None
    return {
        "segments": new.tolist(),
        "angle": angle,
        "extent": extent.tolist(),
        "source": "tracked",
        "age": round(elapsed + geo["age"], 4),
        "visible": visible,
    }


class PaintTracker:
    def __init__(self):
        self.last = None

    def update(self, t, frame, objects):
        gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
        mask = np.zeros_like(gray)
        for obj in objects.values():
            l, b, r, y = obj["box"]
            cv.rectangle(mask, (l, b), (r, y), 255, -1)
        for k, p in objects.items():
            if p["kind"] or p["bars"] or p["box"][3] - p["box"][1] < 40:
                continue
            geo = None
            if self.last:
                ts, prev, old = self.last
                if k in old and old[k]["kind"] == 0:
                    geo = propagate(prev, gray, old[k], p, mask, t - ts)
            if geo is None:
                geo = search(gray, p["box"], mask)
            if geo:
                p["paint"] = geo
        self.last = t, gray, objects


def measure_axis(p, v, sign):
    geo = p["paint"]
    rotation = axis(geo["angle"])
    origin = foot(p["box"])
    centers = (np.mean(geo["segments"], axis=1) - origin) @ rotation[0]
    pitch = float(np.median(np.diff(centers)))
    lo, hi = geo["extent"]
    if (
        pitch <= 0
        or lo > 0.12 * pitch
        or hi < -0.12 * pitch
        or centers[0] > pitch
        or centers[-1] < -pitch
    ):
        return None
    # Intersect the bottom edge of the box with the crossing band.
    a, _, b, y = v["box"]
    u, w = (np.array([[a, y], [b, y]]) - origin) @ rotation.T
    d = w - u
    if abs(d[1]) < 1e-6:
        if not lo <= u[1] <= hi + 0.18 * pitch:
            return None
        left, right = 0.0, 1.0
    else:
        left, right = sorted(((lo - u[1]) / d[1], (hi + 0.18 * pitch - u[1]) / d[1]))
        left, right = max(0.0, left), min(1.0, right)
        if left > right:
            return None
    near, far = sorted(sign * (u[0] + s * d[0]) for s in (left, right))
    if far <= 0 or near >= 3 * pitch:
        return None
    return {
        "intervals": float(max(0, near) / pitch),
        "pitch_px": pitch,
        "direction": sign,
        "boundary_x": float(origin[0] + sign * 3 * pitch * rotation[0, 0]),
        "angle": geo["angle"],
        "paint_source": geo["source"],
        "priority": "review"
        if geo["source"] == "tracked" or near >= 2 * pitch
        else "high",
    }


def draw_paint(frame, p, point):
    geo = geometry(p)
    if not geo:
        return
    for i, (a, b) in enumerate(geo["segments"]):
        if i in geo.get("visible", range(4)):
            cv.line(frame, point(*a), point(*b), (255, 240, 30), 4)
        else:
            for f in (0, 0.4, 0.8):
                diff = np.subtract(b, a)
                cv.line(
                    frame,
                    point(*(a + f * diff)),
                    point(*(a + (f + 0.2) * diff)),
                    (255, 130, 255),
                    3,
                )
