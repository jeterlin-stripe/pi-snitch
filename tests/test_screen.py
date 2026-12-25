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


def play(scene, turn=lambda t: 0.0, paint=lambda t: None, hz=10, seconds=4):
    model = Screen()
    found = []
    for i in range(int(seconds * hz)):
        t = i / hz
        found += [(t, *r) for r in model.update(t, scene(t), turn(t), paint(t))]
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
