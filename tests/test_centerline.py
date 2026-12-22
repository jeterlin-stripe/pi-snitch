import numpy as np
import pytest

from dashcam.centerline import Centerline

PAIR = {"left": [[0.39, 0.45], [0.39, 0.95]], "right": [[0.41, 0.45], [0.41, 0.95]]}


def vehicle(x, y=0.68, h=0.12):
    return [x - 0.04, y - h, x + 0.04, y]


def simulate(xs, loss=False):
    rules = Centerline()
    events = []
    for i, x in enumerate(xs):
        boxes = {1: vehicle(x)}
        pair = None if loss and i == 7 else PAIR
        events.extend(e for _, e in rules.update(i / 10, pair, boxes, 0, None))
    return events


PATH = [0.55] * 6 + [0.43, 0.4, 0.36] + [0.25] * 9 + [0.38, 0.42] + [0.55] * 7


def test_two_crossings():
    results = simulate(PATH)
    assert [e["kind"] for e in results] == ["double_yellow_crossing"] * 2
    assert [e["direction"] for e in results] == ["left", "right"]


def test_single_crossing_needs_no_return():
    assert len(simulate(PATH[:17])) == 1


def test_straddling_and_missing_paint():
    assert not simulate([0.6] * 6 + [0.39, 0.41] * 12 + [0.6] * 6)
    assert not simulate(PATH[:17], loss=True)


def motion(x, sign, dy=0, base=0.65):
    rules = Centerline()
    events = []
    for i in range(13):
        y = base + sign * i * 0.01
        box = vehicle(x, y, 0.17 + sign * i * 0.007)
        flow = None if dy is None else np.tile([y, dy], (10, 1))
        events.extend(e for _, e in rules.update(i / 10, PAIR, {1: box}, 0, flow))
    return events


@pytest.mark.parametrize(("x", "sign"), [(0.55, 1), (0.24, -1)])
def test_wrong_way_once(x, sign):
    events = motion(x, sign)
    assert len(events) == 1 and events[0]["kind"] == "wrong_way"
    assert not events[0]["projected"]


def test_normal_traffic_and_camera_motion():
    assert not motion(0.55, -1)
    assert not motion(0.24, 1)
    assert not motion(0.55, 1, 0.01)
    assert not motion(0.55, 1, None)
    assert not motion(0.55, 1, -0.01)


def test_projection_limits():
    assert motion(0.24, -1, base=0.44)[0]["projected"]
    assert not motion(0.24, -1, base=0.25)


def test_layout_warning():
    from dashcam.centerline import flag_layout

    events = [
        {"kind": "wrong_way", "settled_s": t, "track_id": k, "reason": reason}
        for t, k, reason in [
            (1, "1-1", "left"),
            (3, "1-2", "right"),
            (4, "2-3", "left"),
            (16, "2-4", "right"),
        ]
    ]
    flag_layout(events)
    assert [bool(e.get("layout_uncertain")) for e in events] == [
        True,
        True,
        False,
        False,
    ]


@pytest.mark.parametrize("direction", [-1, 1])
def test_partial_crossing(direction):
    from dashcam.centerline import PartialCrossing

    rule = PartialCrossing()
    results = []
    for i, delta in enumerate([0.01, 0.015, 0.03, 0.07, 0.08, 0.09, 0.10, 0.11, 0.12]):
        results.extend(
            rule.update(i / 10, PAIR, {1: vehicle(0.4 + direction * delta)}, i >= 3)
        )
    assert len(results) == 1
    event = results[0][1]
    assert event["uncertain"] and event["kind"] == "possible_double_yellow_crossing"
    assert event["direction"] == ("left" if direction < 0 else "right")


@pytest.mark.parametrize(
    "mode", ["loss", "short_only", "starts_clear", "straddle", "one_frame"]
)
def test_no_partial_crossing(mode):
    from dashcam.centerline import PartialCrossing

    rule = PartialCrossing()
    for i in range(12):
        pair = None if mode == "loss" and i == 2 else PAIR
        x = 0.4 if i < 3 or mode == "straddle" else 0.55
        if (mode == "starts_clear" and i == 0) or (mode == "one_frame" and i >= 1):
            x = 0.55
        assert not rule.update(i / 10, pair, {1: vehicle(x)}, mode != "short_only")


def test_extended_fit_requires_matching_paint():
    from dashcam.centerline import compatible_pair

    longer = {
        "left": [[0.39, 0.25], [0.39, 0.95]],
        "right": [[0.41, 0.25], [0.41, 0.95]],
    }
    assert compatible_pair(longer, PAIR)
    assert not compatible_pair(longer, None)
    assert not compatible_pair(longer, dict(PAIR, right=[[0.6, 0.45], [0.65, 0.95]]))


def approach(steps, road, x=0.65):
    rules = Centerline()
    events = []
    y = 0.5
    for i, step in enumerate(steps):
        flow = np.column_stack((np.full(len(road), y), road))
        y += step
        box = vehicle(x, y, 0.1 + i * 0.012)
        events.extend(rules.update(i / 10, PAIR, {7: box}, 0, flow))
    return events


def test_parked_car_in_moving_camera():
    # The parked car and speed-varying foreground expand faster than median flow.
    assert not approach([0.022] * 10, [0.016] * 10)
    assert not approach([0.022] * 10, [0.01] * 6 + [0.023] * 4)
    assert not approach([0.012] * 6 + [0.07, 0.08], [0.011] * 10)


def test_independent_approach_still_detected():
    events = approach([0.024] * 11, [0.01] * 10)
    assert len(events) == 1 and events[0][1]["reason"] == "approaching on right"


def test_edge_clipped_vehicle_is_not_scored():
    assert not approach([0.024] * 11, [0.01] * 10, x=0.97)
