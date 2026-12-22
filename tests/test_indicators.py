import numpy as np
import pytest

from dashcam.indicators import analyze, features
from tools.car_review import lamps


def simulation(
    color, side="left", centers=(0.5, 1.2, 1.9, 2.6, 3.3, 4, 4.7, 5.4), fps=30
):
    rows = []
    for i in range(6 * fps):
        t = i / fps
        car = np.full((100, 200, 3), 45, np.uint8)
        if any(abs(t - c) < 0.14 for c in centers):
            if side in ("left", "both"):
                car[30:48, 20:40] = color
            if side in ("right", "both"):
                car[30:48, 150:170] = color
        rows.append(
            [t, *[features(car[y:d, x:r], amber) for (x, y, r, d), amber in lamps(car)]]
        )
    return rows


@pytest.mark.parametrize("color", [(0, 160, 255), (240, 240, 240), (0, 0, 240)])
@pytest.mark.parametrize("fps", [15, 30, 60])
def test_repeated_light(color, fps):
    result = analyze(simulation(color, fps=fps), "left", 2, 5)
    assert result["before"]["count"] == 3
    assert result["during"]["status"] == "blink pattern"
    assert result["during"]["count"] == 4
    assert not result["blink_centers_s"]["right"]


def test_amber_only():
    rows = simulation((0, 160, 255))
    for _, left, _ in rows:
        left[1:] = [200, 255]
    assert analyze(rows, "left", 2, 5)["during"]["count"] == 4


def test_red_only():
    rows = simulation((0, 0, 240))
    for _, left, _ in rows:
        left[1] = 45
    assert analyze(rows, "left", 2, 5)["during"]["count"] == 4


def test_opposite_side():
    result = analyze(simulation((0, 160, 255), "right"), "left", 2, 5)
    assert result["blink_centers_s"]["right"]
    assert result["during"]["count"] == 0


@pytest.mark.parametrize("color", [(0, 0, 255), (240, 240, 240), (0, 160, 255)])
def test_braking_exposure_and_hazards(color):
    result = analyze(simulation(color, "both"), "left", 2, 5)
    assert not any(result["blink_centers_s"].values())


@pytest.mark.parametrize("centers", [(1.5,), (0.7, 1.2, 2.3), ()])
def test_glare(centers):
    assert not analyze(simulation((255, 255, 255), centers=centers), "left", 2, 5)[
        "blink_centers_s"
    ]["left"]


def test_stops_early():
    result = analyze(
        simulation((255, 255, 255), centers=(0.5, 1.2, 1.9, 2.6)), "left", 2, 5
    )
    assert result["before"]["status"] == "blink pattern"
    assert result["during"]["status"] == "partial blink pattern"


def test_gap_breaks_sequence():
    rows = simulation((0, 160, 255), centers=(1.2, 1.9, 2.6))
    rows = [(t, None, None) if 2.1 < t < 2.4 else (t, l, r) for t, l, r in rows]
    result = analyze(rows, "left", 2, 5)
    assert result["during"]["status"] == "incomplete coverage"
    assert result["before"]["count"] == 0
