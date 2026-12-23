import json
import subprocess
from fractions import Fraction

import cv2 as cv
import numpy as np
import pytest

from dashcam import analyze, media
from tools import lane_review

BOX = [220, 120, 420, 270]


def clip(path, *, rate, period, seconds=4):
    """A gray car whose amber lamp flashes for 0.33 s. A zero period keeps it lit."""
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        "640x360",
    ]
    cmd += ["-r", str(rate), "-i", "-", "-c:v", "libx264", "-crf", "12"]
    cmd += ["-pix_fmt", "yuv420p", str(path)]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as pipe:
        for i in range(round(seconds * rate)):
            frame = np.full((360, 640, 3), 60, np.uint8)
            cv.rectangle(frame, (220, 120), (419, 269), (45, 45, 45), -1)
            if not period or i / rate % period < 0.33:
                cv.rectangle(frame, (235, 180), (270, 200), (0, 145, 255), -1)
            pipe.stdin.write(frame.tobytes())
    assert not pipe.returncode


def reports(src, out):
    out.mkdir()
    cars = analyze.Cars(False)
    with (out / "tracks.jsonl").open("x") as cache:
        for t, frame, _ in media.frames(src, 10):
            tracks = [[*BOX, 3, 0.9, 2, 0]]
            print(json.dumps([t, tracks]), file=cache)
            cars.observe(t, frame, tracks)
    unified = {"events": [], "plates": {}, "reports": []}
    analyze.car_reports(src, out, cars, unified)
    return unified


@pytest.mark.parametrize("suffix", [".mp4", ".ts"])
@pytest.mark.parametrize("rate", [15, 24, 25, 30])
def test_flashing_car_is_reported(tmp_path, suffix, rate):
    src = tmp_path / f"road{suffix}"
    clip(src, rate=rate, period=0.66)
    assert media.frame_rate(src) == rate
    unified = reports(src, tmp_path / "out")
    (event,) = unified["events"]
    assert event["kind"] == "Amber flashes" and event["status"] == "observation"
    assert (tmp_path / "out" / event["evidence"]).is_file()


def test_steady_amber_is_not_reported(tmp_path):
    src = tmp_path / "road.ts"
    clip(src, rate=24, period=0)
    unified = reports(src, tmp_path / "out")
    assert not unified["events"] and not unified["reports"]


def test_crossing_review_reads_transport_stream(tmp_path):
    src = tmp_path / "road.ts"
    clip(src, rate=24, period=0.66)
    times = [t for t, _, _ in media.frames(src, 10)][10:20]
    event = [
        (t, [x, 0.0, 0.05, 0.05, 0.4, 20])
        for t, x in zip(times, np.linspace(0.5, -0.5, 10))
    ]
    text = lane_review.review(src, tmp_path, 1, event, {t: BOX for t in times})
    assert "Moving right" in text
    assert (tmp_path / "crossing-1.mp4").is_file()


def test_missing_frame_rate_is_measured(tmp_path, monkeypatch):
    src = tmp_path / "road.mp4"
    clip(src, rate=25, period=0, seconds=1)
    monkeypatch.setattr(media, "probe", lambda path: {"avg_frame_rate": "0/0"})
    monkeypatch.setattr(media, "scan", lambda path: {"median_step": 0.04})
    assert media.frame_rate(src) == Fraction(25)
