import json
from pathlib import Path

import cv2 as cv
import numpy as np
import pytest

from dashcam.media import frames
from dashcam.oblique import PairReview, crossings, measure


@pytest.mark.parametrize("yellow", [True, False])
def test_pair_at_vehicle_base(yellow):
    frame = np.zeros((540, 960, 3), np.uint8)
    box = (320, 240, 680, 400)
    for shift in (-6, 6):
        if yellow:
            cv.line(frame, (100, 500 + shift), (900, 300 + shift), (0, 220, 255), 4)
        else:
            cv.line(frame, (400 + shift, 500), (600 + shift, 300), (245, 245, 245), 3)
        if shift < 0:
            assert measure(frame, box, yellow) is None
    assert measure(frame, box, yellow)["x"] == pytest.approx(500, abs=6)


def samples(positions):
    for i, pos in enumerate(positions):
        x = 500 if pos is None else 500 - pos * 240
        hit = None if pos is None else {"x": 500, "pos": pos, "slope": -1}
        yield {
            "t": i / 10,
            "width": 1920,
            "box": [x, 600, x + 240, 700],
            "white": hit,
            "yellow": hit,
        }


@pytest.mark.parametrize("direction", [1, -1])
def test_full_crossing(direction):
    positions = [1.2, 1.1, 0.9, 0.65, 0.45, 0.25, 0.1, -0.1]
    rows = list(samples(positions if direction == 1 else [1 - p for p in positions]))
    for color in ("yellow", "white"):
        ((evidence, gap),) = crossings(rows, color)
        assert not gap
        assert evidence[1][color]["pos"] == pytest.approx(0.5, abs=0.06)
    assert not list(crossings(samples([1.3, 1.2, 1.1, 0.9, 0.8, 0.9, 1.1]), "yellow"))


def test_paint_gap_requires_continuous_track_and_matching_geometry():
    rows = list(
        samples([1.2, 1.1, 0.95, 0.88, 0.8, 0.74, None, None, 0.15, 0.11, 0.09, 0.05])
    )
    rows[6]["box"] = [380, 600, 620, 700]
    rows[7]["box"] = [420, 600, 660, 700]
    assert not list(crossings(rows, "yellow"))
    ((evidence, gap),) = crossings(rows, "white")
    assert gap and [r["t"] for r in evidence] == [0.1, 0.5, 0.8]
    assert not list(crossings(rows[:6] + rows[7:], "white"))
    rows[8]["white"]["slope"] = -1.25
    assert not list(crossings(rows, "white"))


def test_optional_side_view_recording():
    video = Path("data/fixtures/oblique.mp4")
    cache = video.with_suffix(".jsonl")
    if not video.exists() or not cache.exists():
        pytest.skip("Optional local side-view recording and matching 10 Hz tracks")
    review = PairReview()
    tracks = dict(map(json.loads, cache.read_text().splitlines()))
    for t, frame, _ in frames(video, 10):
        review.observe(t, frame, tracks[t])
    found = [
        (k, color, gap)
        for k, rows in review.rows.items()
        for color in ("yellow", "white")
        for _, gap in crossings(rows, color)
    ]
    assert len(found) == 2
    assert found[0][0] == found[1][0]
    assert [(color, gap) for _, color, gap in found] == [
        ("yellow", False),
        ("white", True),
    ]
