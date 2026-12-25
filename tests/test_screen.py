import json

import cv2 as cv
import numpy as np
import pytest

from dashcam import screen
from dashcam.media import scan
from dashcam.model import checksum
from dashcam.screen import Screen, segments


def box(middle, width, bottom=0.8, key=1, kind=2):
    return (key, kind, middle - width / 2, bottom - width, middle + width / 2, bottom)


def play(
    scene,
    turn=lambda t: 0.0,
    paint=lambda t: None,
    hz=10,
    seconds=4,
    motion=lambda t: None,
):
    model = Screen()
    found = []
    for i in range(int(seconds * hz)):
        t = i / hz
        found += [
            (t, *r) for r in model.update(t, scene(t), turn(t), paint(t), motion(t))
        ]
    return found


def under(t):
    """Paint below the left half of vehicle 1, off its middle."""
    return {1: [0.4]}


@pytest.mark.parametrize("hz", [5, 7, 10])
def test_sideways_movement(hz):
    # One full vehicle width to the right in two seconds, across a line.
    scene = lambda t: [box(0.4 + 0.1 * min(t, 2) / 2, 0.1)]
    found = play(scene, paint=under, hz=hz)
    assert found and all(z[1:] == ("sideways", 1) for z in found)
    assert found[0][0] > 1
    # Without a line under the vehicle, or with one beside it.
    assert not play(scene, hz=hz)
    assert not play(scene, paint=lambda t: {1: [0.7]}, hz=hz)
    assert not play(scene, paint=lambda t: under(t) if t == 1 else {}, hz=hz)


def test_harmless_movement_is_ignored():
    still = lambda *a, **k: not play(*a, paint=under, **k)
    # Closing in on a vehicle that keeps its place in the next lane.
    grows = lambda t: 0.05 * 1.35**t
    assert still(lambda t: [box(0.5 + 1.2 * grows(t), grows(t))])
    # Passing a parked vehicle. Its visible side makes it seem to move across.
    size = lambda t: 0.05 * 2**t
    assert still(lambda t: [box(0.5 + (1 + 0.8 * t) * size(t), size(t))], seconds=2)
    # Turning moves the whole view, including the distant background.
    turning = lambda t: [box(0.3 + 0.1 * t, 0.1)]
    assert not still(turning)
    assert still(turning, turn=lambda t: 0.01 if t else 0.0)
    # Being passed squeezes the box against the frame edge from 2.7 s onward.
    size = lambda t: 0.09 * 1.35**t
    passed = lambda t: (
        1,
        2,
        max(0.0, 0.5 - 2.5 * size(t)),
        0.5,
        0.5 - 1.5 * size(t),
        0.8,
    )
    assert still(lambda t: [passed(t)], seconds=3.8)
    # A single misplaced box.
    assert still(lambda t: [box(0.7 if round(t, 1) == 2.0 else 0.4, 0.1)])
    # Too far away to judge.
    assert still(lambda t: [box(0.4 + 0.02 * t, 0.02)])


def test_line_below_a_vehicle():
    still = lambda t: [box(0.5, 0.1)]
    found = play(still, paint=lambda t: {1: [0.1]} if t >= 2 else {1: [0.6]})
    assert {z[1:] for z in found} == {("on a line", 1)} and found[0][0] >= 2
    assert not play(still, paint=lambda t: {1: [0.6, -0.7]})
    # One stray reading, and paint below another vehicle.
    assert not play(still, paint=lambda t: {1: [0.0]} if t == 2 else {})
    assert not play(still, paint=lambda t: {9: [0.0]})


def test_person_near_a_vehicle():
    car = box(0.4, 0.1)
    person = lambda x, bottom, size=0.15: (7, 0, x, bottom - size, x + 0.04, bottom)
    close = person(0.5, 0.8)
    assert play(lambda t: [car, close])[0][1:] == ("near a person", 1)
    assert not play(lambda t: [car, close] if t in (1, 1.1) else [car])
    # A scooter rider beside the vehicle. A parked scooter elsewhere changes nothing.
    scooter = lambda x: (9, 3, x, 0.7, x + 0.05, 0.82)
    assert not play(lambda t: [car, close, scooter(0.495)])
    assert play(lambda t: [car, close, scooter(0.8)])
    # Off to the side, far behind, too small, or with no vehicle.
    for other in (person(0.8, 0.8), person(0.5, 0.65), person(0.5, 0.8, 0.03)):
        assert not play(lambda t, other=other: [car, other])
    assert not play(lambda t: [person(0.5, 0.8)])


def nearer(t, start=40, speed=10):
    """A vehicle straight ahead whose distance shrinks at `speed` in m/s."""
    width = 1.8 * 0.65 / (start - speed * t)
    return box(0.4, width, bottom=0.6)


def test_parked_and_waiting_vehicles_are_ignored():
    paint = lambda t: {1: [0.1]}
    parked = lambda t: [nearer(t + 1)]
    # Driving toward a parked vehicle beside a line. Without the camera car's own
    # motion the approach has to be the other vehicle's.
    driving, stopped = lambda t: 0.15, lambda t: 0.0
    assert not play(parked, paint=paint, motion=driving, seconds=2.5)
    assert play(parked, paint=paint, motion=stopped, seconds=2.5)
    assert play(parked, paint=paint, seconds=2.5)
    # Both cars wait at a light, with paint and a pedestrian next to the other one.
    walker = (7, 0, 0.46, 0.65, 0.5, 0.8)
    waiting = lambda t: [box(0.4 + 0.001 * (round(t * 10) % 2), 0.1), walker]
    late = lambda found: [z for z in found if z[0] > 0.5]
    assert not late(play(waiting, paint=paint, motion=stopped))
    assert {z[1] for z in late(play(waiting, paint=paint, motion=lambda t: 0.03))} == {
        "near a person",
        "on a line",
    }
    # The other car moves off while the camera car still waits.
    leaving = lambda t: [box(0.4 + 0.02 * t, 0.1)]
    assert late(play(leaving, paint=paint, motion=stopped))


def test_driving_past_a_person_while_the_camera_car_waits():
    walker = (7, 0, 0.7, 0.45, 0.72, 0.55)
    scene = lambda t: [nearer(t), walker]
    stopped = lambda t: 0.0
    found = play(scene, motion=stopped, seconds=3)
    assert found and {z[1:] for z in found} == {("drives past a person", 1)}
    assert not play(scene, motion=lambda t: 0.15, seconds=3)
    assert not play(lambda t: [nearer(t)], motion=stopped, seconds=3)
    assert not play(lambda t: [nearer(t, speed=2), walker], motion=stopped, seconds=3)
    rider = (9, 3, 0.695, 0.48, 0.725, 0.56)
    assert not play(lambda t: [nearer(t), walker, rider], motion=stopped, seconds=3)


def test_background_motion_ignores_vehicles():
    rng = np.random.default_rng(3)
    scene = cv.GaussianBlur(rng.integers(0, 255, (130, 520), np.uint8), (0, 0), 2)
    scene = cv.normalize(scene, None, 0, 255, cv.NORM_MINMAX)
    still, shifted = scene[:, :480].copy(), scene[:, 6:486].copy()
    assert screen.background(None, still, []) is None
    assert screen.background(still, still, []) == pytest.approx(0, abs=1e-4)
    assert screen.background(still, shifted, []) == pytest.approx(6 / 480, rel=0.1)
    # A truck covering most of the view drives off. The rest stays where it was.
    truck = (1, 7, 0.2, 0.0, 0.95, 0.6)
    passing = still.copy()
    passing[:, 96:456] = shifted[:, 96:456]
    assert screen.background(still, passing, [truck]) == pytest.approx(0, abs=1e-3)
    assert screen.background(np.full((130, 480), 9, np.uint8), still, []) is None


def test_detector_sees_the_road_band(monkeypatch):
    seen = {}

    class Boxes:
        def cpu(self):
            return self

        numpy = cpu

    class Model:
        def __init__(self, cfg):
            self.net = self

        def reset(self):
            pass

        def predict(self, frame, **options):
            seen["shape"], seen["first"] = frame.shape, frame[0, 0, 0]
            return [type("Result", (), {"boxes": Boxes()})]

        def track(self, boxes):
            return [[100, 50, 300, 200, 4, 0.9, 2, 0]]

    monkeypatch.setattr(screen, "Detector", Model)
    frame = np.repeat(np.arange(540) % 256, 960).reshape(540, 960, 1)
    frame = np.repeat(frame, 3, 2).astype(np.uint8)
    _, ((key, kind, _, top, _, bottom),) = screen.Watcher().step(0, frame)
    assert seen["shape"] == (416, 960, 3) and seen["first"] == 108
    # Boxes come back in whole-frame positions.
    assert (key, kind) == (4, 2)
    assert (top, bottom) == pytest.approx((158 / 540, 308 / 540))


def test_intervals_merge_and_stay_inside():
    assert segments([], 60) == []
    assert segments([4], 60) == [[0, 8]]
    assert segments([15, 16, 25, 58], 60) == [[9, 29], [52, 60]]


def video(path, seconds=40):
    writer = cv.VideoWriter(str(path), cv.VideoWriter_fourcc(*"mp4v"), 10, (320, 180))
    for i in range(seconds * 10):
        writer.write(np.full((180, 320, 3), i % 250, np.uint8))
    writer.release()


def test_saved_clips(tmp_path, monkeypatch):
    src = tmp_path / "drive.mp4"
    video(src)
    before = checksum(src)
    events = {25.0: [("sideways", 4)], 25.1: [("sideways", 4), ("on a line", 5)]}
    monkeypatch.setattr(
        screen,
        "watch",
        lambda *a: ((i / 10, events.get(i / 10, []), []) for i in range(400)),
    )
    out = tmp_path / "out"
    screen.run(src, out)
    data = json.loads((out / "screen.json").read_text())
    (clip,) = data["clips"]
    assert (clip["start_s"], clip["end_s"]) == (19, 29.1)
    assert clip["reasons"] == ["on a line", "sideways"] and clip["vehicles"] == 2
    assert data["kept_s"] == 10.1 and data["source_sha256"] == before
    assert clip["sha256"] == checksum(out / clip["file"])
    # Copying starts at a keyframe, so it may include a little more.
    assert 10 <= scan(out / clip["file"])["duration"] <= 12
    assert checksum(src) == before
    with pytest.raises(FileExistsError):
        screen.run(src, out)


def test_nothing_to_save(tmp_path, monkeypatch):
    src = tmp_path / "drive.mp4"
    video(src, 2)
    monkeypatch.setattr(screen, "watch", lambda *a: iter([(0, [], [])]))
    screen.run(src, tmp_path / "out")
    data = json.loads((tmp_path / "out" / "screen.json").read_text())
    assert data["clips"] == [] and data["kept_s"] == 0
    for bad in ({"hz": 1}, {"center": 2}):
        with pytest.raises(ValueError):
            screen.run(src, tmp_path / "bad", **bad)
    assert not (tmp_path / "bad").exists()
