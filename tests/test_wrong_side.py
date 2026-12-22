import numpy as np
import pytest

from dashcam.wrong_side import WrongSide

PAIR = {"left": [[0.39, 0.45], [0.39, 0.95]], "right": [[0.41, 0.45], [0.41, 0.95]]}


def run_track(
    x=0.24,
    velocity=-0.009,
    scale=-0.006,
    road=0.002,
    base=0.69,
    count=21,
    missing=(),
    switch=False,
):
    detector = WrongSide()
    events = []
    for i in range(count):
        y = base + i * velocity
        h = 0.21 + i * scale
        box = [x - 0.05, y - h, x + 0.05, y]
        flow = np.tile([y, road], (10, 1)) if road is not None else None
        k = 2 if switch and i >= 8 else 1
        events.extend(
            detector.update(i / 10, None if i in missing else PAIR, {k: box}, flow)
        )
    return events


def test_already_left_without_observed_crossing():
    [(k, e)] = run_track()
    assert k == 1 and e["kind"] == "wrong_side"
    assert e["crossing_s"] == 0 and e["confirmed_s"] == 1
    assert e["duration_s"] == 2 and e["direct_samples"] == 21
    assert e["settled_s"] == 2 and not e["projected"]


def test_pacing_camera():
    [(_, e)] = run_track(velocity=0, scale=0, road=0.012)
    assert "keeping pace" in e["direction_evidence"]


@pytest.mark.parametrize(
    "params",
    [
        {"x": 0.6},
        {"x": 0.39},
        {"velocity": 0.01, "scale": 0.008},
        {"velocity": 0, "scale": 0, "road": 0},
        {"road": None},
        {"road": -0.02},
        {"velocity": 0.003, "scale": 0.002, "road": 0.003},
        {"count": 9},
        {"count": 16, "missing": (8,)},
        {"count": 16, "switch": True},
        {"base": 0.43, "velocity": 0, "scale": 0, "road": 0.012},
    ],
)
def test_exclusions(params):
    assert not run_track(**params)


def test_does_not_bridge_long_absence():
    rule = WrongSide()
    for i in [0, 1, 2, 3, 4, 5, 6, 15, 16, 17, 18, 19, 20]:
        assert not rule.update(
            i / 10, PAIR, {1: [0.2, 0.48, 0.3, 0.65]}, np.tile([0.65, 0.02], (10, 1))
        )


def test_stale_flow_cannot_extend_forever():
    rule = WrongSide()
    events = []
    for i in range(45):
        flow = np.tile([0.65, 0.015], (10, 1)) if i < 12 else None
        events.extend(rule.update(i / 10, PAIR, {1: [0.2, 0.48, 0.3, 0.65]}, flow))
    assert len(events) == 1 and events[0][1]["settled_s"] < 3


def test_return_to_correct_side_ends_alert():
    rule = WrongSide()
    events = []
    for i in range(23):
        x = 0.22 if i <= 14 else 0.65
        events.extend(
            rule.update(
                i / 10,
                PAIR,
                {1: [x, 0.48, x + 0.08, 0.65]},
                np.tile([0.65, 0.015], (10, 1)),
            )
        )
    assert len(events) == 1 and events[0][1]["settled_s"] == 1.4
