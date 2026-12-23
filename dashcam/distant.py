"""Manual-only screening of distant pedestrian occlusions on a central road crop."""

from .straddle import box_overlap


def center(box):
    return (box[0] + box[2]) / 2


def observe(model, frame, objects):
    """Return person and vehicle boxes in source coordinates, independent of tracking."""
    h, w = frame.shape[:2]
    if not any(
        o["kind"]
        and w * 0.03 <= o["box"][2] - o["box"][0] <= w * 0.2
        and w * 0.25 < center(o["box"]) < w * 0.75
        for o in objects.values()
    ):
        return [], []
    x, y = w // 4, int(0.35 * h)
    roi = frame[y : int(0.8 * h), x : 3 * w // 4]
    boxes = (
        model.net.predict(
            roi,
            device="cpu",
            imgsz=1280,
            rect=True,
            conf=0.2,
            classes=[0, 2, 5, 7],
            verbose=False,
            save=False,
        )[0]
        .boxes.cpu()
        .numpy()
    )
    people = []
    vehicles = []
    for a, b, r, d, score, kind in boxes.data:
        if min(a, b, roi.shape[1] - r, roi.shape[0] - d) < 2:
            continue
        box = [int(a) + x, int(b) + y, int(r) + x, int(d) + y]
        if kind == 0:
            if (
                score >= 0.35
                and max(20, h * 0.022) <= d - b <= h * 0.065
                and 0.2 < (r - a) / (d - b) < 0.75
            ):
                people.append(box)
        elif r - a >= w * 0.03:
            vehicles.append(box)
    return people, vehicles


def _endpoint(rows, index, person, step):
    """Require three unambiguous observations on the visible side of the gap."""
    t, _, _ = rows[index]
    h = person[3] - person[1]
    boxes = {t: person}
    for k in (1, 2):
        sec, people, _ = rows[index + k * step]
        nearby = [
            p
            for p in people
            if abs(center(p) - center(person)) < 0.55 * h
            and abs(p[3] - person[3]) < 0.25 * h
            and 0.7 * h < p[3] - p[1] < 1.4 * h
        ]
        if len(nearby) != 1:
            return None
        boxes[sec] = nearby[0]
    return boxes


def _passage(window, a, b):
    """Follow overlapping vehicle boxes from one side of the pedestrian to the other."""
    t = window[0][0]
    u = window[-1][0]
    h = a[3] - a[1]
    sign = 1 if center(b) > center(a) else -1
    for first in window[0][2]:
        if not 0 < sign * (center(first) - center(a)) < 2.5 * h:
            continue
        car = first
        track = {t: first}
        cover = []
        for sec, people, vehicles in window[1:]:
            prev = car
            car = max(
                vehicles, key=lambda v, prev=prev: box_overlap(prev, v), default=None
            )
            if car is None or box_overlap(prev, car) < 0.5:
                break
            track[sec] = car
            if sec == u:
                continue
            fraction = (sec - t) / (u - t)
            x = center(a) + (center(b) - center(a)) * fraction
            foot = a[3] + (b[3] - a[3]) * fraction
            if any(
                abs(center(p) - x) < 0.5 * h and abs(p[3] - foot) < 0.4 * h
                for p in people
            ):
                break
            if car[0] <= x <= car[2] and car[1] < foot - 0.5 * h and car[3] >= foot:
                cover.append(sec)
        else:
            if (
                0 < sign * (center(b) - center(car)) < 2.5 * h
                and sign * (center(first) - center(car)) >= h
                and len(cover) >= 0.75 * (len(window) - 2)
            ):
                return track, cover
    return None


def _departure(rows, index, sign, track, after):
    """Check visible separation after the gap, never interpolate clearance inside it."""
    car = track[rows[index][0]]
    margins = []
    for sec, _, vehicles in rows[index + 1 : index + 3]:
        previous = car
        car = max(
            vehicles, key=lambda v, prev=previous: box_overlap(prev, v), default=None
        )
        if car is None or box_overlap(previous, car) < 0.5:
            return False
        track[sec] = car
        person = after[sec]
        margins.append(person[0] - car[2] if sign > 0 else car[0] - person[2])
    return 0 < margins[0] < margins[1]


def describe(event):
    direction = "left to right" if event["direction"] > 0 else "right to left"
    relation = (
        "Vehicle behind and separating after the gap."
        if event["separating"]
        else "Separation unresolved."
    )
    return f"Pedestrian moving {direction} in the image. {relation} Crosswalk and clearance unverified."


def gaps(rows):
    """No paint or clearance inferred. A gap requires opposing horizontal motion."""
    events = []
    for i in range(2, len(rows) - 2):
        start, people, cars = rows[i]
        if not people or not cars:
            continue
        for a in people:
            before = _endpoint(rows, i, a, -1)
            if not before:
                continue
            h = a[3] - a[1]
            for j in range(i + 6, min(len(rows) - 2, i + 27)):
                end, returns, _ = rows[j]
                dt = end - start
                if not 0.6 <= dt <= 2.5:
                    continue
                if any(rows[k][0] - rows[k - 1][0] > 0.16 for k in range(i - 1, j + 3)):
                    break
                for b in returns:
                    dx = center(b) - center(a)
                    if not (
                        0.35 * h * dt <= abs(dx) <= 1.5 * h * dt
                        and abs(b[3] - a[3]) <= 0.45 * h
                        and 0.75 * h <= b[3] - b[1] <= 1.35 * h
                    ):
                        continue
                    after = _endpoint(rows, j, b, 1)
                    if not after:
                        continue
                    sign = 1 if dx > 0 else -1
                    if (
                        min(
                            sign * (center(a) - center(before[rows[i - 2][0]])),
                            sign * (center(after[rows[j + 2][0]]) - center(b)),
                        )
                        < 0.06 * h
                    ):
                        continue
                    result = _passage(rows[i : j + 1], a, b)
                    if not result:
                        continue
                    track, cover = result
                    separating = _departure(rows, j, sign, track, after)
                    events.append(
                        {
                            "before_s": start,
                            "after_s": end,
                            "overlap_samples_s": cover,
                            "direction": sign,
                            "direction_source": "visible image motion on both sides of gap",
                            "separating": separating,
                            "crop_people": before | after,
                            "crop_vehicle": track,
                        }
                    )
                    break
                else:
                    continue
                break
    return events
