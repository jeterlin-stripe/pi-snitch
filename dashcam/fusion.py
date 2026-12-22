"""Join same-source mask observations and visible stripe geometry for local review."""

from itertools import pairwise

import numpy as np

from .paint import axis, foot, geometry
from .stripe_gap import stopped_at_edge


def coordinates(p, v):
    """Express ground points in stripe pitches relative to the first visible bar."""
    geo = geometry(p)
    if not geo:
        return None
    angle = geo["angle"]
    along = axis(angle)[0]
    centers = np.asarray(geo["segments"]).mean(axis=1)
    spacing = np.diff(centers @ along)
    if len(spacing) != 3 or min(spacing) <= 0 or max(spacing) > 1.3 * min(spacing):
        return None
    pitch = float(np.median(spacing))
    origin = centers[0]
    pos = float((foot(p["box"]) - origin) @ along / pitch)
    a, _, b, y = v["box"]
    ends = sorted(float((np.array([x, y]) - origin) @ along / pitch) for x in (a, b))
    return pos, ends, pitch, angle, geo


def motion(rows, index, pid, vid, angle):
    """Use only fresh paint for walking direction and check car motion separately."""
    t = rows[index][0]
    walkers = []
    cars = []
    for sec, obs in rows[max(0, index - 6) : index + 7]:
        if abs(t - sec) > 0.61 or pid not in obs or vid not in obs:
            continue
        p, v = obs[pid], obs[vid]
        if p["kind"] or not v["kind"]:
            continue
        sample = coordinates(p, v)
        if not sample or abs(angle - sample[3]) > 10:
            continue
        pos, (left, right), _, _, geo = sample
        if geo["source"] != "tracked":
            walkers.append((sec, pos))
        cars.append((sec, left, right))
    sign = 0
    moving = False
    if len(walkers) >= 4 and walkers[-1][0] - walkers[0][0] >= 0.29:
        delta = walkers[-1][1] - walkers[0][1]
        d = 1 if delta > 0 else -1
        if abs(delta) >= 0.4 and all(
            b[0] - a[0] <= 0.21 and -0.06 <= d * (b[1] - a[1]) <= 0.5
            for a, b in pairwise(walkers)
        ):
            sign = d
    if len(cars) >= 4 and cars[-1][0] - cars[0][0] >= 0.29:
        for edge in (1, 2):
            shift = cars[-1][edge] - cars[0][edge]
            if abs(shift) >= 0.15 and all(
                b[0] - a[0] <= 0.21 and abs(b[edge] - a[edge]) < 0.55
                for a, b in pairwise(cars)
            ):
                moving = True
    return sign, moving


def evaluate(rows, index, pid, vid):
    _, obs = rows[index]
    p, v = obs[pid], obs[vid]
    if p["kind"] or not v["kind"]:
        raise ValueError("Track classes disagree with segmentation")
    sample = coordinates(p, v)
    if not sample:
        return {"status": "review", "reason": "No reliable stripe spacing"}
    pos, ends, pitch, angle, geo = sample
    if not -1 <= pos <= 4:
        return {"status": "review", "reason": "Paint too far from pedestrian"}
    sign, moving = motion(rows, index, pid, vid, angle)
    if not sign:
        return {"status": "review", "reason": "Walking direction unresolved"}
    if not moving or stopped_at_edge(rows, index, pid, vid, pitch):
        return {"status": "excluded", "reason": "Insufficient vehicle movement"}
    near, far = sorted(sign * (edge - pos) for edge in ends)
    if far <= 0:
        return {"status": "excluded", "reason": "Behind pedestrian"}
    if near >= 3:
        return {"status": "excluded", "reason": "At least three intervals"}
    edge = np.clip(foot(p["box"])[0], v["box"][0], v["box"][2])
    offset = ([edge, v["box"][3]] - foot(p["box"])) @ axis(angle)[1]
    lo, hi = geo["extent"]
    # Only used with both ground points near the same connected mask.
    if (
        not lo - 0.35 * pitch <= 0 <= hi + 0.35 * pitch
        or not lo - 0.35 * pitch <= offset <= hi + 0.35 * pitch
    ):
        return {"status": "review", "reason": "Uncertain crossing boundary"}
    return {
        "status": "measured",
        "intervals": float(max(0, near)),
        "direction": sign,
        "pitch_px": pitch,
        "angle": angle,
        "paint_source": geo["source"],
        "direction_source": "stripe-relative motion",
    }


def combine(data, regions):
    if (
        not data.get("source_sha256")
        or data["source_sha256"] != regions["source_sha256"]
    ):
        raise ValueError("Segmentation source mismatch")
    rows = data["detections"]
    lookup = {t: i for i, (t, _) in enumerate(rows)}
    existing = {}
    for event in data["candidates"]:
        for m in event.get("measurements", []):
            pid = (
                event["person_before"]
                if m["time_s"] <= event["before_s"]
                else event["person_after"]
            )
            existing[m["time_s"], str(pid), str(event["vehicle"])] = m
    checks = []
    seen = set()
    for r in sorted(regions["observations"], key=lambda r: r["time_s"]):
        t = r["time_s"]
        if t not in lookup:
            raise ValueError("Mask timestamp mismatch")
        for pid, vid in r["pairs"]:
            key = t, str(pid), str(vid)
            if key in seen:
                continue
            seen.add(key)
            if key in existing:
                hit = {"status": "supported", **existing[key]}
            else:
                hit = evaluate(rows, lookup[t], str(pid), str(vid))
            checks.append(
                {
                    "time_s": t,
                    "person": str(pid),
                    "vehicle": str(vid),
                    "image": r.get("image"),
                    **hit,
                }
            )
    return checks


def extras(rows):
    """Sample outside the regular cadence when paint and motion merit a mask check."""
    selected = set()
    for index, (t, obs) in enumerate(rows):
        for pid, p in obs.items():
            if p["kind"] or not geometry(p):
                continue
            for vid, v in obs.items():
                if not v["kind"]:
                    continue
                if evaluate(rows, index, pid, vid)["status"] == "measured":
                    selected.add(round(t, 2))
                    break
    return selected


def groups(checks):
    groups = []
    recent = {}
    for c in checks:
        if c["status"] != "measured":
            continue
        key = c["person"], c["vehicle"]
        group = recent.get(key)
        if not group or c["time_s"] - group[-1]["time_s"] > 0.55:
            group = []
            recent[key] = group
            groups.append(group)
        group.append(c)
    return groups
