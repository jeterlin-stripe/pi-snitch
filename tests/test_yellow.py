import cv2 as cv
import numpy as np
import pytest

from dashcam.yellow import DoubleYellow, draw_pair


def road(color=(0, 210, 255), count=2, length=150, spacing=22):
    frame = np.zeros((540, 960, 3), np.uint8)
    for i in range(count):
        cv.line(
            frame,
            (400 + i * spacing, 280),
            (310 + i * spacing, 280 + length),
            color,
            12,
        )
    return frame


def test_pair_and_reset():
    detector = DoubleYellow(0.48, 0.94)
    frame = road()
    assert detector.update(frame) is None
    assert detector.update(frame) is None
    pair = detector.update(frame)
    assert pair["left"][0][0] == pytest.approx(400 / 960, abs=0.012)
    assert pair["right"][1][0] == pytest.approx(332 / 960, abs=0.012)
    assert detector.update(road(count=0)) is None
    assert detector.update(frame) is None
    draw_pair(frame, pair)
    assert np.any(frame[:100])


@pytest.mark.parametrize(
    "kwargs",
    [
        {"count": 1},
        {"color": (255, 255, 255)},
        {"length": 40},
        {"spacing": 140},
        {"spacing": 8},
        {"color": (0, 0, 255)},
    ],
)
def test_reject(kwargs):
    assert DoubleYellow(0.48, 0.94).find(road(**kwargs)) is None


def test_perspective():
    frame = np.zeros((540, 960, 3), np.uint8)
    for i in range(2):
        cv.fillPoly(
            frame,
            [
                np.int32(
                    [
                        [400 + i * 10, 270],
                        [406 + i * 10, 270],
                        [232 + i * 45, 480],
                        [207 + i * 45, 480],
                    ]
                )
            ],
            (0, 200, 230),
        )
    assert DoubleYellow(0.48, 0.94).find(frame) is not None
