import cv2 as cv
import numpy as np
import pytest

from dashcam.paint import axis, foot, measure_axis, propagate, search
from dashcam.stripe_gap import evidence_rank

BOX = [340, 140, 380, 240]


def scene(angle=0, count=4, bright=75):
    frame = np.full((480, 720), 24, np.uint8)
    for x in (240, 320, 400, 480)[:count]:
        cv.rectangle(frame, (x - 14, 225), (x + 14, 265), bright, -1)
    return cv.warpAffine(
        frame, cv.getRotationMatrix2D((360, 240), -angle, 1), (720, 480)
    )


@pytest.mark.parametrize("angle", [0, 20, -30, 45, 60, 90])
def test_dark_angled_crossing(angle):
    paint = search(scene(angle), BOX)
    assert paint["angle"] == angle
    assert paint["source"] == "adaptive"
    assert len(paint["segments"]) == 4


def test_missing_or_flat():
    assert search(scene(count=3), BOX) is None
    assert search(scene(bright=34), BOX) is None
    mask = np.zeros_like(scene())
    mask[:, 460:] = 255
    assert search(scene(), BOX, mask) is None


def test_short_flow_with_motion():
    before = scene()
    after = np.roll(scene(count=3), 4, axis=1)
    mask = np.zeros_like(before)
    p = {"box": BOX, "paint": search(before, BOX)}
    match = propagate(before, after, p, p, mask, 0.1)
    assert match["visible"] == [0, 1, 2]
    assert match["source"] == "tracked"
    assert match["segments"][0][0][0] == pytest.approx(
        p["paint"]["segments"][0][0][0] + 4, abs=1
    )
    assert not propagate(before, scene(count=1), p, p, mask, 0.1)
    assert not propagate(before, after, p, p, mask, 0.3)
    match["age"] = 0.4
    assert not propagate(after, after, {"box": BOX, "paint": match}, p, mask, 0.1)


@pytest.mark.parametrize("angle", [-30, 30, 90])
def test_measure_along_crossing(angle):
    p = {"box": BOX, "paint": search(scene(angle), BOX)}
    for distance in (120, 270):
        x, y = foot(BOX) + axis(angle)[0] * distance
        vehicle = {"box": [x - 3, y - 100, x + 3, y]}
        hit = measure_axis(p, vehicle, 1)
        if distance == 120:
            assert hit["intervals"] == pytest.approx(1.5, abs=0.08)
            assert not measure_axis(p, vehicle, -1)
        else:
            assert hit is None


def test_prefer_visible_paint():
    assert evidence_rank({"intervals": 1.3}) < evidence_rank(
        {"intervals": 0.7, "paint_source": "tracked"}
    )
