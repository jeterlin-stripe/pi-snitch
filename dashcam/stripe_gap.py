"""Screen visible pedestrian and vehicle pairs using local zebra stripe spacing."""

from itertools import pairwise
from statistics import median

from .paint import axis, foot, measure_axis


def center(box):
    return (box[0] + box[2]) / 2


def direction(rows, index, pid):
    """Require sustained lateral movement relative to the visible stripe pattern."""
    t = rows[index][0]
    points = []
    ref = rows[index][1][pid].get("paint", {}).get("angle", 0)
    for sec, obs in rows[max(0, index - 6) : index + 7]:
        p = obs.get(pid)
        if not p or p["kind"] or abs(sec - t) > 0.65:
            continue
        if p.get("paint"):
            geo = p["paint"]
            # A propagated stripe can move with the occluder. Infer walking
            # direction from independently detected paint only.
            if geo["source"] != "tracked" and abs(geo["angle"] - ref) <= 12:
                a, b = geo["segments"][0]
                points.append(
                    (
                        sec,
                        float(
                            (foot(p["box"]) - [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2])
                            @ axis(geo["angle"])[0]
                        ),
                    )
                )
            continue
        if not p["bars"] or abs(ref) > 12:
            continue
        bar = p["bars"][0]
        points.append((sec, center(p["box"]) - (bar[0] + bar[1]) / 2))
    if len(points) < 4 or points[-1][0] - points[0][0] < 0.29:
        return 0
    box = rows[index][1][pid]["box"]
    delta = points[-1][1] - points[0][1]
    # A change of stripe group can shift the reference by an entire pitch.
    if any(abs(b[1] - a[1]) > 0.55 * (box[3] - box[1]) for a, b in pairwise(points)):
        return 0
    if abs(delta) < 0.4 * (box[3] - box[1]):
        return 0
    sign = 1 if delta > 0 else -1
    if any(sign * (b[1] - a[1]) < -0.2 * abs(delta) for a, b in pairwise(points)):
        return 0
    return sign


def measure(person, vehicle, sign):
    if sign and person.get("paint"):
        return measure_axis(person, vehicle, sign)
    bars = person["bars"]
    if not sign or len(bars) < 4:
        return None
    centers = [(a + b) / 2 for a, b, _ in bars]
    pitch = median([b - a for a, b in pairwise(centers)])
    if pitch <= 0:
        return None
    box = person["box"]
    x = center(box)
    l, top, r, bottom = vehicle["box"]
    band = person.get("band")
    if not band or not band[0] - 0.12 * pitch <= box[3] <= band[1] + 0.12 * pitch:
        return None
    if not band[0] <= bottom <= band[1] + 0.18 * pitch or top >= band[1]:
        return None
    if not centers[0] - pitch <= x <= centers[-1] + pitch:
        return None
    if (sign > 0 and r <= x) or (sign < 0 and l >= x):
        return None
    edge = l if sign > 0 else r
    gap = max(0, sign * (edge - x)) / pitch
    if gap >= 3:
        return None
    return {
        "intervals": gap,
        "pitch_px": pitch,
        "direction": sign,
        "boundary_x": x + sign * 3 * pitch,
        "priority": "high" if gap < 2 else "review",
    }


def stopped_at_edge(rows, index, pid, vid, pitch):
    """Suppress a stable box touching the approach edge on a stable road view."""
    tolerance = max(2, 0.04 * pitch)
    # Search windows containing this sample, including either end of the stop.
    for start in range(max(0, index - 4), min(index + 1, len(rows) - 4)):
        window = rows[start : start + 5]
        if not 0.35 <= window[-1][0] - window[0][0] <= 0.45:
            continue
        samples = []
        for _, obs in window:
            p, v = obs.get(pid), obs.get(vid)
            if not p or not v or not p.get("band") or not p["bars"]:
                break
            box = v["box"]
            edge = p["band"][0]
            if abs(box[3] - edge) > tolerance:
                break
            samples.append((*box, edge, p["bars"][0][0]))
        if len(samples) == 5 and all(
            max(axis) - min(axis) <= tolerance for axis in zip(*samples, strict=True)
        ):
            return True
    return False


def screen(rows, events):
    """Retain the occlusion context and also support uninterrupted crossings."""
    linked = {}
    for e in events:
        for i, (t, _) in enumerate(rows):
            if abs(t - e["after_s"]) < 0.01:
                sign = direction(rows, i, e["person_after"])
                if sign:
                    linked[e["person_before"], e["vehicle"]] = (sign, e)
    found = []
    active = {}
    for i, (t, obs) in enumerate(rows):
        for pid, p in obs.items():
            if p["kind"] or not (p["bars"] or p.get("paint")):
                continue
            direct = direction(rows, i, pid)
            for vid, v in obs.items():
                if not v["kind"]:
                    continue
                inferred, event = linked.get((pid, vid), (0, None))
                if event and not 0 <= event["before_s"] - t <= 1:
                    inferred, event = 0, None
                if inferred and direct and inferred != direct:
                    continue
                hit = measure(p, v, direct or inferred)
                if not hit or stopped_at_edge(rows, i, pid, vid, hit["pitch_px"]):
                    continue
                hit.update(
                    time_s=t,
                    direction_source="visible track"
                    if direct
                    else "after visibility gap",
                )
                if event is None:
                    event = active.get((pid, vid))
                    if not event or t - event["after_s"] > 0.3:
                        event = {
                            "before_s": t,
                            "after_s": t,
                            "person_before": pid,
                            "person_after": pid,
                            "vehicle": vid,
                            "overlap_samples_s": [],
                        }
                        found.append(event)
                        active[pid, vid] = event
                    event["after_s"] = t
                event.setdefault("measurements", []).append(hit)
                if hit.get("paint_source") == "tracked" and (
                    "tracked_min" not in event
                    or hit["intervals"] < event["tracked_min"]["intervals"]
                ):
                    event["tracked_min"] = hit
                if "best" not in event or evidence_rank(hit) < evidence_rank(
                    event["best"]
                ):
                    event["best"] = hit
    return events + found


def evidence_rank(hit):
    return hit.get("paint_source") == "tracked", hit["intervals"]
