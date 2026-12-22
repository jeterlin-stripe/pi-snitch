import numpy as np

from dashcam.amber import amber_runs, patch
from tools.signal_review import plate_side


def example():
    car = np.zeros((100, 160, 3), np.uint8)
    car[42:50, 74:92] = (0, 145, 255)
    spot = patch(car)
    return [(i / 30, spot if i % 20 < 8 else None) for i in range(60)]


def test_oblique_indicator_and_uncertain_text():
    rows = example()
    assert len(amber_runs(rows)) == 3
    anchors = {0: ("ABC-1234", 0.21, []), 20 / 30: ("ABD-1234", 0.22, [])}
    assert plate_side(rows, anchors)[1] == "right"
    anchors[0] = ("ABC-1234", 0.83, [])
    assert plate_side(rows, anchors)[1] is None


def test_reflections_and_gaps():
    rows = example()
    assert not amber_runs(rows[:40])
    assert not amber_runs(rows[:10] + rows[18:])
    assert not amber_runs([(t, rows[0][1]) for t, _ in rows])
    assert not amber_runs(
        [(t, (0.05, 0.5, 100) if 0.6 < t < 1 and spot else spot) for t, spot in rows]
    )


def test_reject_red_and_road():
    car = np.zeros((100, 160, 3), np.uint8)
    car[42:50, 74:92] = (0, 0, 255)
    car[82:94, 34:72] = (0, 145, 255)
    assert patch(car) is None
