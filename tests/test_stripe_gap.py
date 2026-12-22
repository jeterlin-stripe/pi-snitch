import pytest

from dashcam.stripe_gap import measure, screen


def person(x=400):
    return {
        "kind": 0,
        "box": [x - 15, 100, x + 15, 200],
        "bars": [[i - 16, i + 16, 208] for i in (300, 400, 500, 600)],
        "band": [195, 218],
    }


def car(x, y=210):
    return {"kind": 2, "box": [x, 90, x + 100, y]}


@pytest.mark.parametrize("sign", [1, -1])
def test_cutoffs(sign):
    for gap, priority in [
        (0, "high"),
        (199, "high"),
        (200, "review"),
        (299, "review"),
        (300, None),
        (400, None),
    ]:
        vehicle = car(400 + gap if sign == 1 else 300 - gap)
        hit = measure(person(), vehicle, sign)
        if priority:
            assert hit["priority"] == priority
            assert hit["intervals"] == pytest.approx(gap / 100)
            assert hit["boundary_x"] == 400 + sign * 300
        else:
            assert hit is None


def test_reject_unknown_behind_or_off_crossing():
    assert not measure(person(), car(500), 0)
    assert not measure(person(), car(200), 1)
    assert not measure(person(), car(500), -1)
    assert not measure(person(), car(500, 180), 1)
    assert not measure(person(), car(500, 260), 1)
    assert not measure(person() | {"bars": []}, car(500), 1)
    assert not measure(person() | {"band": [230, 240]}, car(500, 235), 1)
    assert measure(person(), car(350), 1)["intervals"] == 0


def test_uninterrupted_and_closest():
    rows = [(i / 10, {1: person(400 + 15 * i), 2: car(600 - 10 * i)}) for i in range(6)]
    (event,) = screen(rows, [])
    assert event["best"]["time_s"] == 0.5
    assert event["best"]["direction_source"] == "visible track"
    assert len(event["measurements"]) == 6


def test_stationary_person_and_shifted_reference():
    rows = [(i / 10, {1: person(), 2: car(500)}) for i in range(6)]
    assert screen(rows, []) == []
    for _, obs in rows[3:]:
        obs[1]["bars"] = [[a - 100, b - 100, y] for a, b, y in obs[1]["bars"]]
    assert screen(rows, []) == []


def test_no_measurement_in_gap():
    rows = [(0, {1: person(), 2: car(500)}), (0.1, {2: car(360)})]
    rows.extend(((i + 2) / 10, {3: person(400 + 15 * i)}) for i in range(6))
    link = {
        "before_s": 0,
        "after_s": 0.2,
        "person_before": 1,
        "person_after": 3,
        "vehicle": 2,
    }
    (event,) = screen(rows, [link])
    assert [m["time_s"] for m in event["measurements"]] == [0]
    assert event["best"]["direction_source"] == "after visibility gap"


@pytest.mark.parametrize(
    "case", ["stopped_before", "stopped_at_edge", "passing_behind", "three_or_more"]
)
@pytest.mark.parametrize("sign", [-1, 1])
def test_negative_sequences(case, sign):
    from dashcam.pedestrian import candidates

    rows = []
    for i in range(12):
        x = 350 + 15 * i
        if case.startswith("stopped"):
            limit = 194 if case == "stopped_before" else 195
            v = car(460 + i % 2, min(limit, 165 + 10 * i))
        elif case == "passing_behind":
            v = car(170 + 10 * i, 195 + 2 * i)
        else:
            v = car(350 + 15 * 11 + 300, 195 + 2 * i)
        if sign < 0:
            x = 900 - x
            l, t, r, b = v["box"]
            v["box"] = [900 - r, t, 900 - l, b]
        rows.append((i / 10, {1: person(x), 2: v}))
    assert screen(rows, candidates(rows)) == []


def test_moving_vehicle_on_first_paint_row():
    rows = [
        (i / 10, {1: person(350 + 15 * i), 2: car(520 - 10 * i, 195)}) for i in range(8)
    ]
    (event,) = screen(rows, [])
    assert event["best"]["priority"] == "high"
