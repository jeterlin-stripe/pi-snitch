import numpy as np
import pytest

from dashcam.lane_pass import crossings, stripes
from tools.lane_review import interpolate


def observations(offsets):
    return [
        (i / 10, [(offset, -1, 0.14, 0.04, 0.65, 0.3)])
        for i, offset in enumerate(offsets)
    ]


@pytest.mark.parametrize("sign", [-1, 1])
def test_crossing_from_broken_paint(sign):
    records = []
    for i in range(25):
        gray = np.full((220, 500), 65, np.uint8)
        x = 200 + sign * (60 - 5 * i)
        for row in range(2, 80):
            if row % 20 < 12:
                gray[100 + row, x - row - 7 : x - row + 7] = 210
        records.append((i / 10, stripes(gray, (150, 40, 250, 100))))
    (event,) = crossings(records)
    assert abs(event[0][0] - 0.2) <= 0.11
    assert abs(event[-1][0] - 2.2) <= 0.11
    assert sign * event[0][1][0] > 0.49
    assert sign * event[-1][1][0] < -0.49


def test_approach_and_return():
    approach = list(np.linspace(0.9, 0.35, 20))
    assert not crossings(observations(approach + approach[::-1]))


def test_missing_center():
    rows = observations(np.linspace(0.6, -0.6, 25))
    assert not crossings(rows[:10] + rows[15:])
    assert interpolate([1.0, 1.4], np.array([1.0, 2.0]), 1.2, 0.15) is None
    assert interpolate([1.0, 1.1], np.array([1.0, 2.0]), 1.05, 0.15) == pytest.approx(
        1.5
    )


def test_blank():
    assert not stripes(np.zeros((100, 200), np.uint8), (40, 20, 120, 60))


def test_line_position_with_even_and_odd_widths():
    # The search region has an even or odd width depending on the image edge.
    for left in (100, 41):
        gray = np.full((300, 400), 60, np.uint8)
        gray[:, left + 48 : left + 60] = 200
        # An upright line fits both the left- and right-leaning searches.
        lines = stripes(gray, [left, 20, left + 100, 120])
        assert len(lines) == 2
        for line in lines:
            assert line[0] == pytest.approx(0.04, abs=0.01)
            assert line[2] == pytest.approx(0.12, abs=0.01)
        assert not stripes(
            np.full((300, 400), 200, np.uint8), [left, 20, left + 100, 120]
        )
