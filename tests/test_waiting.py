import cv2 as cv
import numpy as np
import pytest

from dashcam import waiting

SIZE = (1920, 1080)
PERSON = (540, 550, 590, 700)
CAR, WALKER, MOTORCYCLE = 2, 0, 3


def box(place, key, kind, sure=0.8):
    return [*map(float, place), float(key), sure, float(kind), 0.0]


def oncoming(t, at=5.0, left=640):
    """A car that comes closer and reaches the person's feet at time `at`."""
    bottom = 700 + 60 * (t - at)
    return left, bottom - 130, left + 220, bottom


def drive(car, person=lambda t: PERSON, end=10.0, extra=lambda t: []):
    rows = []
    for t in np.arange(0, end, 0.1).round(1):
        boxes = [box(car(t), 7, CAR)] if car(t) else []
        if person(t):
            boxes.append(box(person(t), 1, WALKER))
        rows.append((float(t), boxes + extra(t)))
    return rows


def keys(rows, start=0, end=10):
    return [e["vehicle"] for e in waiting.passes(rows, start, end, 1080)]


def test_stops():
    speed = lambda t: 0.2 if t < 3 or 8 <= t < 9 else 0.001
    motion = [(t, speed(t)) for t in np.arange(0, 10, 0.1).round(1)]
    ((start, end),) = waiting.stops(motion)
    assert 2.9 <= start <= 3.2 and 7.8 <= end <= 8.1
    assert waiting.stops([]) == []


def test_vehicle_driving_past_a_waiting_person():
    (event,) = waiting.passes(drive(oncoming), 0, 10, 1080)
    assert event["vehicle"] == 7 and event["person"] == 1
    assert 4.5 <= event["time"] <= 5.5 and 0.5 < event["gap_m"] < 1.5
    # Too far to the side, about 6 m.
    assert keys(drive(lambda t: oncoming(t, left=1100))) == []
    # Nothing is measured outside a stop.
    assert keys(drive(oncoming), 7, 10) == []


def test_vehicles_that_do_not_pass():
    # Waiting for the person, at the same level.
    assert keys(drive(lambda t: (640, 570, 860, 700))) == []
    # Stopping before the crosswalk.
    assert keys(drive(lambda t: oncoming(min(t, 4)))) == []
    # Crossing traffic behind the person, from left to right.
    assert keys(drive(lambda t: (200 * t, 560, 200 * t + 220, 690))) == []


def test_the_person_has_to_be_there_on_foot():
    gone = lambda until, back: lambda t: None if until < t < back else PERSON
    # Hidden by another vehicle just as this one arrives.
    assert keys(drive(oncoming, gone(4.4, 10))) == [7]
    assert keys(drive(oncoming, gone(1, 5.3))) == [7]
    assert keys(drive(oncoming, gone(3, 7))) == []
    # A rider.
    scooter = lambda t: [box((530, 620, 600, 720), 9, MOTORCYCLE)]
    assert keys(drive(oncoming, extra=scooter)) == []
    # A rider whose motorcycle is only recognized at times.
    rows = [
        (t, [*b, box(PERSON, 1, MOTORCYCLE if i % 4 == 0 else WALKER)])
        for i, (t, b) in enumerate(drive(oncoming, gone(-1, 99)))
    ]
    assert keys(rows) == []
    # Something that looks like a person for a moment.
    assert keys(drive(oncoming, lambda t: PERSON if 4.8 < t < 5.1 else None)) == []


def test_passing_in_front_of_or_behind_a_walker():
    def walker(speed):
        # Within reach of the car, which is on the right, when it arrives.
        def place(t):
            left = 540 + speed * (t - 5)
            return left, 550, left + 50, 700

        return place

    assert keys(drive(oncoming, walker(100))) == [7]
    # Already across the path of the car.
    assert keys(drive(oncoming, walker(-100))) == []
    # Hardly moving, so there is no clear direction.
    assert keys(drive(oncoming, walker(-10))) == [7]
    # Too few sightings for a direction.
    boxes = [(t, PERSON) for t in (4.9, 5.0)]
    assert not waiting.behind(boxes, 5.0, oncoming(5))


def test_a_vehicle_that_stops_at_the_persons_level():
    # It comes closer but never gets past the feet.
    def car(t):
        return oncoming(min(t, 4.8))

    assert keys(drive(car)) == []
    # Standing at that level, with boxes that jump now and then.
    jumps = {4.0: -80, 5.5: 60}
    place = lambda t: (640, 570, 860, 700 + jumps.get(t, 0))
    assert keys(drive(place)) == []


def test_a_vehicle_first_seen_beside_the_person():
    assert keys(drive(lambda t: oncoming(t) if t >= 5 else None)) == [7]


def test_somebody_who_has_walked_away():
    # 3 m in front of the car, then at its side, and 5 m away when it arrives.
    def walker(t):
        left = 840 - 124 * t
        return left, 550, left + 50, 700

    ((_, boxes),) = [r for r in drive(oncoming, walker) if r[0] == 5]
    assert boxes[0][0] - (boxes[1][0] + boxes[1][2]) / 2 > 3 / 1.7 * 150
    assert keys(drive(oncoming, walker)) == []


def test_close_up_tells_walkers_from_riders():
    from dashcam.segment import Mapillary

    model = object.__new__(Mapillary)
    model.walkers, model.riders = [1], [2, 3]
    views = []

    def scores(view, height):
        views.append(view.shape)
        out = np.zeros((4, 50, 80))
        out[0] = 0.5
        out[2, :, 40:] = 0.9
        return out

    model.scores = scores
    frame = np.zeros((1080, 1920, 3), np.uint8)
    walker, rider = model.on_foot(frame, PERSON)
    assert walker == 0 and 0.3 < rider < 0.7
    # Also at the edges of the image.
    for place in ((0, 0, 50, 150), (1870, 930, 1920, 1080)):
        assert len(model.on_foot(frame, place)) == 2
    assert all(min(shape) > 0 for shape in views)


def test_partly_hidden_person_is_not_measured():
    front = box((500, 600, 700, 800), 8, CAR)
    behind = box((500, 560, 700, 690), 8, CAR)
    person = box(PERSON, 1, WALKER)
    assert waiting.people([person, front], 1080) == []
    assert waiting.people([person, behind], 1080) == [person]
    assert waiting.people([box(PERSON, 1, WALKER, 0.1)], 1080) == []


@pytest.fixture
def clip(tmp_path):
    src = tmp_path / "stop.mp4"
    video = cv.VideoWriter(str(src), cv.VideoWriter_fourcc(*"mp4v"), 10, SIZE)
    for _ in range(100):
        video.write(np.zeros((1080, 1920, 3), np.uint8))
    video.release()
    return src


def crosswalk(rows=(60, 65), loaded=None, foot=(0.6, 0.0)):
    class Model:
        def __init__(self):
            if loaded is not None:
                loaded.append(1)

        def predict(self, frame):
            mask = np.zeros((2, 96, 168))
            mask[1, slice(*rows), 40:140] = 0.9
            return mask

        def on_foot(self, frame, box):
            return foot

    return Model


def test_report_needs_a_crosswalk(clip, tmp_path):
    rows = drive(oncoming)
    still = [(t, 0.001) for t, _ in rows]

    def run(tracks, motion, model):
        events = []
        waiting.report(clip, tmp_path, tracks, motion, model, SIZE, events)
        return events

    (event,) = run(rows, still, crosswalk())
    assert event["kind"] == waiting.KIND and event["track"] == 7
    assert event["status"] == "manual" and "light was not checked" in event["detail"]
    assert event["start"] <= event["end"]
    assert cv.imread(str(tmp_path / event["evidence"])).shape == (1080, 1920, 3)
    # The crosswalk is somewhere else, or there is none.
    assert run(rows, still, crosswalk((85, 90))) == []
    assert run(rows, still, crosswalk((0, 0))) == []
    # A close look shows a rider whose motorcycle the tracker missed.
    assert run(rows, still, crosswalk(foot=(0.0, 0.5))) == []
    # Without a clear answer the entry stays.
    assert len(run(rows, still, crosswalk(foot=(0.0, 0.0)))) == 1
    # The slow model stays unloaded without a close pass or a stop.
    loaded = []
    model = crosswalk(loaded=loaded)
    assert run(drive(lambda t: None), still, model) == []
    assert run(rows, [(t, 0.2) for t, _ in rows], model) == []
    assert not loaded
