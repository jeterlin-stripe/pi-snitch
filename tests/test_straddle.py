import json
from argparse import Namespace
from pathlib import Path

import pytest

from dashcam.model import checksum
from dashcam.straddle import candidates
from dashcam.wheel_review import analyze_pair


def hit(index, x=0, gap=4, clearance=10):
    return {
        "frame_index": index,
        "time_s": index / 30,
        "box": [x, 0, x + 100, 80],
        "gap_px": gap,
        "clearance_px": clearance,
        "stripes": [[[0, 0], [0, 12]], [[8, 0], [8, 12]]],
    }


def test_grouping_keeps_cars_and_long_gaps_separate():
    hits = [hit(0), hit(0, 220), hit(1, 221), hit(3, 4), hit(7, 6)]
    assert [c["observation_indices"] for c in candidates(hits, 0.1)] == [
        [0, 3],
        [1, 2],
        [4],
    ]
    assert candidates([], 0.1) == []
    assert len(candidates([hit(0), hit(0, 3)], 0.1)) == 2


def test_best_frame_uses_visibility_and_clearance():
    hits = [hit(0, gap=12), hit(1), hit(2, gap=0, clearance=2)]
    (event,) = candidates(hits, 0.1)
    assert event["best_frame"] == 1
    assert event["image"] == "sample-1.png"


def test_local_double_white_video(tmp_path):
    root = Path(__file__).resolve().parents[1]
    src = root / "data/fixtures/double-white.mp4"
    if not src.is_file():
        pytest.skip("Local double white line fixture absent")
    assert (
        checksum(src)
        == "41131e9952f173fbba02c6fdce21acd6e4e0e166d15f7118ea4ba815057484b9"
    )
    out = tmp_path / "review"
    analyze_pair(Namespace(input=src, out=out, config=root / "configs/baseline.yaml"))
    data = json.loads((out / "straddle.json").read_text())
    assert data["frames"] == 256
    (event,) = data["candidates"]
    assert event["observation_indices"] == list(range(11))
    assert len(data["observations"]) == 11
    first = data["observations"][0]
    assert first["frame_index"] == 149
    assert first["time_s"] == pytest.approx(4.967, abs=0.001)
    assert 730 < (first["box"][0] + first["box"][2]) / 2 < 810
    assert event["end_s"] == pytest.approx(5.333, abs=0.001)
    assert (out / event["image"]).stat().st_size > 0
    assert event["image"] in (out / "report.md").read_text()
    assert (out / "straddle.mp4").stat().st_size > 0
