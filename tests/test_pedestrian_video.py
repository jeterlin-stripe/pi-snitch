"""Offline end-to-end check using the owner’s local clip."""

import json
import subprocess
import sys
from pathlib import Path

import cv2 as cv
import pytest

from dashcam.model import checksum


def test_local_pedestrian_video(tmp_path):
    root = Path(__file__).resolve().parents[1]
    src = root / "data/fixtures/pedestrian.mp4"
    if not src.is_file():
        pytest.skip("Local pedestrian recording absent")
    digest = "a4d7f17fd11589ef9aa576c078d1156cf2b038289ba13759e781239232c2d8ce"
    assert checksum(src) == digest
    out = tmp_path / "review"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "dashcam.pedestrian",
            "--input",
            str(src),
            "--out",
            str(out),
        ],
        cwd=root,
        check=True,
    )
    review = json.loads((out / "review.json").read_text())
    assert review["source_sha256"] == digest
    assert review["samples"] == 138
    (event,) = review["candidates"]
    best = event["best"]
    assert best["time_s"] == pytest.approx(5.8)
    assert best["intervals"] == pytest.approx(1.37, abs=0.05)
    assert best["priority"] == "high" and best["direction"] == 1
    assert best["direction_source"] == "after visibility gap"
    assert (event["before_s"], event["after_s"]) == (6.1, 6.8)
    assert all(not 6.1 < m["time_s"] < 6.8 for m in event["measurements"])
    samples = dict(review["detections"])
    obs = samples[best["time_s"]]
    assert len(obs[str(event["person_before"])]["bars"]) >= 4
    assert obs[str(event["vehicle"])]["kind"] == 2
    still = "review-1-5.80.png"
    assert still in (out / "report.md").read_text()
    assert cv.imread(str(out / still)) is not None
    assert (out / "review-1.mp4").stat().st_size > 0
    tracked = event["tracked_min"]
    assert tracked["paint_source"] == "tracked"
    assert tracked["priority"] == "review"
    assert tracked["time_s"] == pytest.approx(6.0)
    assert (out / "review-1-6.00.png").is_file()
