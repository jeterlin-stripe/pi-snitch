import json
import shutil
import signal
import threading
import time
from collections import namedtuple

import cv2 as cv
import numpy as np
import pytest

from dashcam import live, screen
from dashcam.live import Keeper, Latest, Segments
from dashcam.media import scan
from dashcam.model import checksum


def test_keeper_waits_merges_and_splits_long_activity(monkeypatch):
    monkeypatch.setattr(live, "BEFORE", 10)
    monkeypatch.setattr(live, "AFTER", 10)
    k = Keeper()
    assert k.take(100) == [] and k.needed(100) == 90
    k.add(30)
    k.add(35)
    assert k.take(44.9) == [] and k.needed(44.9) == 20
    assert k.take(45) == [(20, 45)]
    # A later trigger must not save the same seconds twice.
    k.add(46)
    assert k.take(60) == [(45, 56)]
    # Constant triggers still produce clips while driving continues.
    k = Keeper()
    done = []
    for t in range(100, 260):
        k.add(t)
        done += k.take(t)
    done += k.take(260, final=True)
    assert done == [(90, 150), (150, 210), (210, 260)]


def test_slow_reader_gets_recent_frames(monkeypatch):
    monkeypatch.setattr(live, "WIDTH", 2)
    monkeypatch.setattr(live, "HEIGHT", 1)
    sent = threading.Event()

    class Stream:
        rows = [bytes([i] * 6) for i in range(20)] + [b"cut"]

        def read(self, size):
            if len(self.rows) == 1:
                sent.set()
            return self.rows.pop(0)

    source = Latest(Stream(), 10)
    # The whole recording passes even though nothing has been read yet.
    assert sent.wait(5)
    found = list(source)
    assert [t for t, _ in found] == [1.8, 1.9] and found[-1][1].max() == 19
    assert source.offered == 20


def test_unfinished_segment_is_ignored(tmp_path):
    s = Segments(tmp_path)
    assert s.update() == []
    for i in range(2):
        (tmp_path / f"{i}.ts").touch()
    path = tmp_path / "segments.csv"
    path.write_text("0.ts,0.000,2.000\n1.ts,2.0")
    assert len(s.update()) == 1
    path.write_text("0.ts,0.000,2.000\n1.ts,2.000,4.000\n")
    assert [z[1:] for z in s.update()] == [(0, 2), (2, 4)]
    s.drop(3)
    assert not (tmp_path / "0.ts").exists() and (tmp_path / "1.ts").exists()


class Fake:
    """Trigger at chosen times without a detector."""

    times = ()

    def __init__(self, *a):
        pass

    def reset(self):
        pass

    def step(self, t, frame):
        assert frame.shape == (540, 960, 3)
        return ([("sideways", 3)] if round(t, 1) in self.times else []), []


@pytest.fixture
def drive(tmp_path, monkeypatch):
    path = tmp_path / "drive.mp4"
    writer = cv.VideoWriter(str(path), cv.VideoWriter_fourcc(*"mp4v"), 10, (320, 180))
    for i in range(80):
        writer.write(np.full((180, 320, 3), i * 3, np.uint8))
    writer.release()
    monkeypatch.setattr(live, "Watcher", Fake)
    monkeypatch.setattr(live, "BEFORE", 1)
    monkeypatch.setattr(live, "AFTER", 1)
    return path


def test_recording_keeps_only_the_event(drive, tmp_path, monkeypatch):
    monkeypatch.setattr(Fake, "times", (4.0, 4.1))
    before = checksum(drive)
    out = tmp_path / "out"
    live.run(drive, out)
    clip = json.loads((out / "clip-0001.json").read_text())
    video = out / clip["file"]
    assert clip["start_s"] <= 3 and clip["end_s"] >= 5.1
    assert clip["end_s"] - clip["start_s"] <= 6.5
    assert clip["reasons"] == ["sideways"] and clip["sha256"] == checksum(video)
    # Joined segments have to pass the strict decoder used for analysis.
    info = scan(video)
    assert info["duration"] == pytest.approx(clip["end_s"] - clip["start_s"], abs=0.2)
    assert not info["gaps"]
    # The picture shows the right moment. Brightness rises by 30 each second.
    ok, frame = cv.VideoCapture(str(video)).read()
    assert ok and frame.mean() == pytest.approx(clip["start_s"] * 30, abs=8)
    result = json.loads((out / "live.json").read_text())
    assert result["clips"] == 1 and result["samples_offered"] >= 78
    assert not list(out.glob("buffer/*.ts")) and not list(out.glob("*.part"))
    assert checksum(drive) == before
    with pytest.raises(FileExistsError):
        live.run(drive, out)


def test_quiet_drive_and_full_storage(drive, tmp_path, monkeypatch):
    live.run(drive, tmp_path / "quiet")
    assert not list((tmp_path / "quiet").glob("clip-*"))
    monkeypatch.setattr(Fake, "times", (4.0,))
    usage = namedtuple("usage", "free")
    monkeypatch.setattr(shutil, "disk_usage", lambda _: usage(1000))
    live.run(drive, tmp_path / "full")
    result = json.loads((tmp_path / "full" / "live.json").read_text())
    assert result["clips"] == 0 and result["clips_skipped_for_space"] == 1


def test_stopping_early_saves_the_open_clip(drive, tmp_path, monkeypatch):
    class Stops(Fake):
        def step(self, t, frame):
            if t >= 3:
                signal.raise_signal(signal.SIGTERM)
            return [("sideways", 3)] if t >= 2.5 else [], []

    monkeypatch.setattr(live, "Watcher", Stops)
    begun = time.monotonic()
    out = tmp_path / "out"
    live.run(drive, out)
    assert time.monotonic() - begun < 9
    clip = json.loads((out / "clip-0001.json").read_text())
    assert clip["start_s"] <= 1.5 and 3 <= clip["end_s"] < 7
    assert not scan(out / clip["file"])["gaps"]
    assert not list(out.glob("buffer/*.ts"))


def test_camera_failure_is_reported(tmp_path, monkeypatch):
    monkeypatch.setattr(live, "Watcher", Fake)
    monkeypatch.setattr(shutil, "which", lambda _: "/bin/rpicam-vid")
    original = live.commands
    for script, message in [
        ("exit 1", "No video"),
        ("head -c 62208000 /dev/zero", "unexpectedly"),
    ]:
        monkeypatch.setattr(
            live,
            "commands",
            lambda *a, s=script: (["sh", "-c", s], original(*a)[1]),
        )
        with pytest.raises(ValueError, match=message):
            live.run(None, tmp_path / message.split()[0])


def test_bad_options_and_missing_camera(drive, tmp_path, monkeypatch):
    monkeypatch.setattr(shutil, "which", lambda _: None)
    for args, options in [
        ((None,), {}),
        ((tmp_path / "missing.mp4",), {}),
        ((drive,), {"hz": 1}),
        ((drive,), {"center": 2}),
    ]:
        with pytest.raises(ValueError):
            live.run(*args, tmp_path / "bad", **options)
    assert not (tmp_path / "bad").exists()


def test_converted_model_is_checked(tmp_path):
    with pytest.raises(FileNotFoundError, match="convert_ncnn"):
        screen.converted(tmp_path, "abc")
    (tmp_path / "model.bin").write_bytes(b"weights")
    good = {"model.bin": checksum(tmp_path / "model.bin")}
    record = tmp_path / "converted.json"
    for source, files in [("other", good), ("abc", {"model.bin": "0"})]:
        record.write_text(json.dumps({"source_sha256": source, "files": files}))
        with pytest.raises(ValueError, match="mismatch"):
            screen.converted(tmp_path, "abc")
