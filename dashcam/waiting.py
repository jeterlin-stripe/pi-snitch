"""Find vehicles that drive over a crosswalk close to a person on foot.

A vehicle that passes behind somebody who has already crossed its path is left out.

This works only while the camera car stands still. The crosswalk and everybody's
place in the image are then comparable over time, even when a vehicle hides the
person. Distances assume a person 1.7 m tall and are rough.
"""

from collections import defaultdict
from importlib.util import find_spec

import cv2 as cv
import numpy as np

from .media import frames
from .screen import PERSON, STOPPED, VEHICLES, riding
from .segment import MAP_FILES, MAP_ROOT

KIND = "Passed a person at a crosswalk"
PERSON_HEIGHT = 1.7
# Largest sideways distance in meters between the vehicle and the person.
NEAR = 3.0
# The person has to be seen this close in time to the pass, in seconds. Somebody
# walking covers about 0.7 m in that time. Another vehicle may hide the person at
# the moment itself.
SEEN = 0.5
# A person on foot is recognized as one in at least this many samples and in this
# share of the track. Riders alternate between a person and a motorcycle.
SAMPLES, SHARE = 5, 0.9
# Sideways speed in m/s from which a person is walking in a clear direction.
WALKING = 0.5
# Level difference up to which a vehicle is beside the person, in person heights.
LEVEL = 0.15
# Allowed distance between a ground point and the crosswalk, in person heights.
EDGE = 0.35
# Smallest person height in image heights. Smaller people have unreliable feet.
SMALL = 0.05


def installed():
    """Return whether the optional crosswalk model can be loaded."""
    return bool(find_spec("transformers")) and all(
        (MAP_ROOT / name).is_file() for name in MAP_FILES
    )


def stops(motion, shortest=2.0):
    """Return intervals in which the camera car stood still.

    `motion` holds (time, image widths per second) rows.
    """
    motion = np.array(motion, float).reshape(-1, 2)
    found = []
    for t in motion[:, 0]:
        near = motion[abs(motion[:, 0] - t) <= 0.5, 1]
        if np.median(near) > STOPPED:
            continue
        if found and t - found[-1][1] <= 1:
            found[-1][1] = float(t)
        else:
            found.append([float(t), float(t)])
    return [(a, b) for a, b in found if b - a >= shortest]


def people(boxes, height):
    """Return the boxes of people on foot whose feet are not hidden."""
    plain = [(int(z[4]), int(z[6]), *z[:4]) for z in boxes]
    found = []
    for z, person in zip(boxes, plain):
        l, b, r, y = z[:4]
        if z[6] != PERSON or z[5] < 0.25 or y - b < SMALL * height:
            continue
        hidden = any(
            kind in VEHICLES and a < r and c > l and top < y <= bottom
            for _, kind, a, top, c, bottom in plain
        )
        if not hidden and not riding(person, plain):
            found.append(z)
    return found


def behind(sightings, time, box):
    """Return whether the person is walking away from the vehicle's path."""
    near = [(t - time, z) for t, z in sightings if abs(t - time) <= 1]
    if len({t for t, _ in near}) < 3:
        return False
    times, boxes = np.array([t for t, _ in near]), np.array([z[:4] for _, z in near])
    speed, place = np.polyfit(times, (boxes[:, 0] + boxes[:, 2]) / 2, 1)
    tall = np.median(boxes[:, 3] - boxes[:, 1])
    if abs(speed) / tall * PERSON_HEIGHT < WALKING:
        return False
    return ((box[0] + box[2]) / 2 - place) * speed < 0


def passes(tracks, start, end, height):
    """Return each vehicle's closest pass at the depth of a person on foot.

    A vehicle passes when its lower edge moves through the level of the person's
    feet. Traffic that stays behind or in front of the person does not.
    """
    kinds = defaultdict(list)
    for _, boxes in tracks:
        for z in boxes:
            kinds[int(z[4])].append(z[6] == PERSON)
    walkers = {
        key
        for key, votes in kinds.items()
        if sum(votes) >= SAMPLES and np.mean(votes) >= SHARE
    }
    seen = defaultdict(list)
    paths = defaultdict(list)
    for t, boxes in tracks:
        if not start <= t <= end:
            continue
        for z in people(boxes, height):
            if int(z[4]) in walkers:
                seen[int(z[4])].append((t, z))
        for z in boxes:
            if z[6] in VEHICLES:
                paths[int(z[4])].append((t, z))
    found = []
    for key, path in paths.items():
        best = None
        for t, z in path:
            for sightings in seen.values():
                u, person = min(sightings, key=lambda s: abs(s[0] - t))
                if abs(u - t) > SEEN:
                    continue
                l, b, r, y = person[:4]
                tall = y - b
                if abs(z[3] - y) > LEVEL * tall:
                    continue
                levels = [q[3] for v, q in path if abs(v - t) <= 2]
                # A waiting vehicle or crossing traffic keeps its level. Single
                # misplaced boxes do not count.
                if np.ptp(np.percentile(levels, (10, 90))) < 0.4 * tall:
                    continue
                # It has to drive on past the person.
                if abs(np.median(levels[-5:]) - y) <= LEVEL * tall:
                    continue
                if behind(sightings, t, z):
                    continue
                x = (l + r) / 2
                gap = max(z[0] - x, x - z[2], 0) / tall * PERSON_HEIGHT
                if gap <= NEAR and (best is None or gap < best["gap_m"]):
                    best = {
                        "time": t,
                        "vehicle": key,
                        "box": z[:4],
                        "person": int(person[4]),
                        "person_box": person[:4],
                        "person_seen": u,
                        "gap_m": gap,
                        "sightings": [
                            (v, q[:4]) for v, q in sightings if abs(v - t) <= 1
                        ],
                    }
        if best:
            found.append(best)
    return sorted(found, key=lambda e: e["time"])


def sample_times(tracks, start, end, count=12):
    """Spread mask samples over a stop, at least half a second apart."""
    times = [t for t, _ in tracks if start <= t <= end]
    count = min(count, max(2, int((end - start) / 0.5)))
    return {times[round(i)] for i in np.linspace(0, len(times) - 1, count)}


def on_crosswalk(event, votes, width, height):
    """Return whether the person and the vehicle are both at the crosswalk.

    `votes` counts in how many samples each mask cell showed a crosswalk.
    Vehicles hide parts of it, so two samples are enough.
    """
    mask = votes >= 2
    if not mask.any():
        return False
    h, w = mask.shape
    # The distance from each cell to the nearest crosswalk cell, in pixels.
    away = cv.distanceTransform(np.uint8(~mask), cv.DIST_L2, 5) * (width / w)

    def distance(x, y):
        i = int(np.clip(y * h / height, 0, h - 1))
        j = int(np.clip(x * w / width, 0, w - 1))
        return away[i, j]

    l, b, r, y = event["person_box"]
    limit = EDGE * (y - b)
    a, _, c, bottom = event["box"]
    return distance((l + r) / 2, y) <= limit and any(
        distance(x, bottom) <= limit for x in np.linspace(a, c, 9)
    )


def riders(src, events, model):
    """Return the indices of events in which the person is riding.

    The tracker often misses the motorcycle under a rider. Without a clear
    answer the event stays.
    """
    wanted = defaultdict(list)
    for i, event in enumerate(events):
        seen = event["sightings"]
        for j in {round(x) for x in np.linspace(0, len(seen) - 1, 3)}:
            wanted[seen[j][0]].append((i, seen[j][1]))
    votes = defaultdict(list)
    if wanted:
        for t, frame, _ in frames(src, 10):
            for i, box in wanted.get(t, []):
                walker, rider = model.on_foot(frame, box)
                votes[i].append(rider > walker)
    return {i for i, answers in votes.items() if np.mean(answers) > 0.5}


def annotate(frame, event, mask):
    image = frame.copy()
    h, w = image.shape[:2]
    shape = cv.resize(np.uint8(mask), (w, h), interpolation=cv.INTER_NEAREST)
    edges, _ = cv.findContours(shape, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    cv.drawContours(image, edges, -1, (255, 222, 35), 3)
    for box, color in (
        (event["box"], (0, 170, 255)),
        (event["person_box"], (80, 255, 90)),
    ):
        l, b, r, y = map(round, box)
        cv.rectangle(image, (l, b), (r, y), color, 4)
    return image


def find(src, tracks, motion, load, size):
    """Return confirmed passes and the crosswalk mask of each.

    `load` returns a crosswalk model. It runs only when a vehicle passed close to
    somebody during a stop, because it is slow.
    """
    from .crosswalk import regions

    width, height = size
    stands = []
    for start, end in stops(motion):
        events = passes(tracks, start, end, height)
        if events:
            stands.append((events, sample_times(tracks, start, end)))
    if not stands:
        return []
    model = load()
    votes = [0] * len(stands)
    for t, frame, _ in frames(src, 10):
        used = [i for i, (_, times) in enumerate(stands) if t in times]
        if used:
            mask = regions(model.predict(frame)) > 0
            for i in used:
                votes[i] = votes[i] + mask.astype(int)
    found = [
        (event, votes[i] >= 2)
        for i, (events, _) in enumerate(stands)
        for event in events
        if on_crosswalk(event, votes[i], width, height)
    ]
    riding = riders(src, [event for event, _ in found], model)
    return [z for i, z in enumerate(found) if i not in riding]


def report(src, out, tracks, motion, load, size, events):
    """Add confirmed passes to the timeline, each with one marked still."""
    pending = defaultdict(list)
    for event, mask in find(src, tracks, motion, load, size):
        path = out / "waiting" / f"{event['vehicle']}-{event['time']:.2f}.jpg"
        path.parent.mkdir(exist_ok=True)
        pending[event["time"]].append((path, event, mask))
        events.append(
            {
                "kind": KIND,
                "start": min(event["person_seen"], event["time"]),
                "end": max(event["person_seen"], event["time"]),
                "track": event["vehicle"],
                "detector": "waiting",
                "status": "manual",
                "detail": f"Vehicle {event['vehicle']} · about {event['gap_m']:.1f} m "
                "from a person on foot at a crosswalk. The camera car stood still. "
                "The traffic light was not checked.",
                "evidence": path.relative_to(out).as_posix(),
            }
        )
    if pending:
        for t, frame, _ in frames(src, 10):
            for path, event, mask in pending.pop(t, []):
                if not cv.imwrite(str(path), annotate(frame, event, mask)):
                    raise OSError(path)
        if pending:
            raise ValueError("Missing crosswalk evidence frames")
