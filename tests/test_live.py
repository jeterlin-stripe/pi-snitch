import fcntl
import hashlib
import json
import os
import shutil
import signal
import socket
import subprocess
import threading
import time
from collections import namedtuple
from pathlib import Path

import cv2 as cv
import numpy as np
import pytest

from dashcam import live, screen
from dashcam.live import Keeper, Latest, Segments
from dashcam.media import scan
from dashcam.model import checksum
from tools import recorder_service


def test_keeper_waits_merges_and_splits_long_activity(monkeypatch):
    monkeypatch.setattr(live, "BEFORE", 10)
    monkeypatch.setattr(live, "AFTER", 10)
    monkeypatch.setattr(live, "LONGEST", 60)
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
        (tmp_path / f"{i}.mkv").touch()
    path = tmp_path / "segments.csv"
    path.write_text("0.mkv,0.000,2.000\n1.mkv,2.0")
    assert len(s.update()) == 1
    path.write_text("0.mkv,0.000,2.000\n1.mkv,2.000,4.000\n")
    assert [z[1:] for z in s.update()] == [(0, 2), (2, 4)]
    s.drop(3)
    assert not (tmp_path / "0.mkv").exists() and (tmp_path / "1.mkv").exists()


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
    assert not list(out.glob("dashcam-*")) and not list(out.glob("*.part"))
    assert checksum(drive) == before
    with pytest.raises(FileExistsError):
        live.run(drive, out)


def test_compressing_saved_clips(drive, tmp_path, monkeypatch):
    monkeypatch.setattr(Fake, "times", (4.0, 4.1))
    out = tmp_path / "out"
    live.run(drive, out)
    before = json.loads((out / "clip-0001.json").read_text())
    pictures = scan(out / before["file"])
    # A clip without its record, such as one still being saved, stays untouched.
    (out / "clip-0002.mkv").write_bytes(b"unfinished")
    live.compress(out)
    after = json.loads((out / "clip-0001.json").read_text())
    video = out / after["file"]
    assert video.suffix == ".mp4" and after["sha256"] == checksum(video)
    assert after["recorded"]["sha256"] == before["sha256"]
    assert after["start_s"] == before["start_s"]
    assert not (out / before["file"]).exists() and (out / "clip-0002.mkv").exists()
    info = scan(video)
    assert info["frames"] == pictures["frames"] and not info["gaps"]
    ok, frame = cv.VideoCapture(str(video)).read()
    assert ok and frame.mean() == pytest.approx(after["start_s"] * 30, abs=8)
    # Running again does nothing. A damaged clip is reported and kept.
    live.compress(out)
    save = {**before, "sha256": "0"}
    (out / "clip-0002.json").write_text(json.dumps(save))
    with pytest.raises(ValueError, match="changed"):
        live.compress(out)
    assert (out / "clip-0002.mkv").exists()


@pytest.mark.parametrize("fast", [True, False])
def test_recorded_picture_and_small_frames(tmp_path, monkeypatch, fast):
    """Both encoders keep brightness, color and the order of frames."""
    if fast and not live.library():
        pytest.skip("libjpeg-turbo is not installed")
    if not fast:
        monkeypatch.setattr(live, "library", lambda: None)
    _, command = live.commands(None, tmp_path, 10, 30)
    assert ("dashcam.encode" in command) == fast
    # Left half blue, right half yellow, getting brighter over 1.5 seconds.
    frames = []
    for i in range(45):
        image = np.zeros((1080, 1920, 3), np.uint8)
        image[:, :960] = (60 + 4 * i, 40, 40)
        image[:, 960:] = (30, 60 + 4 * i, 60 + 4 * i)
        frames.append(image)
    raw = b"".join(cv.cvtColor(f, cv.COLOR_BGR2YUV_I420).tobytes() for f in frames)
    done = subprocess.run(command, input=raw, capture_output=True, check=True)
    small = np.frombuffer(done.stdout, np.uint8).reshape(-1, 540, 960, 3)
    assert len(small) == 15
    for k, image in enumerate(small):
        for x in (200, 700):
            wanted = frames[3 * k][500, 2 * x].astype(int)
            # FFmpeg may pick a neighboring frame, at most 4 levels apart.
            assert abs(image[250, x].astype(int) - wanted).max() <= 12
    (row,) = Segments(tmp_path).update()
    assert row[1:] == pytest.approx((0, 1.5), abs=0.05)
    video = cv.VideoCapture(str(row[0]))
    for i in range(45):
        ok, image = video.read()
        assert ok
        for x in (400, 1400):
            wanted = frames[i][500, x].astype(int)
            assert abs(image[500, x].astype(int) - wanted).max() <= 12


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
    assert not list(out.glob("dashcam-*"))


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


def test_each_start_gets_its_own_folder(drive, tmp_path, monkeypatch):
    monkeypatch.setattr(Fake, "times", (4.0,))
    monkeypatch.setattr(live, "clock", lambda: "hardware")
    folder = tmp_path / "drives"
    begun = time.time()
    live.drive(drive, [folder])
    (first,) = folder.glob("drive-*")
    record = json.loads((first / "clip-0001.json").read_text())
    assert record["clock"] == "hardware"
    # The time follows the system clock, not the start of the program.
    assert begun < record["started_at"] - record["start_s"] < begun + 3
    result = json.loads((first / "live.json").read_text())
    assert result["ended"] == "normally" and result["clock"] == "hardware"
    # A camera that delivers nothing leaves no folder behind.
    monkeypatch.setattr(live, "commands", failing("exit 1"))
    with pytest.raises(ValueError, match="No video"):
        live.drive(drive, [folder])
    assert list(folder.glob("drive-*")) == [first]
    with (folder / ".lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        with pytest.raises(ValueError, match="Another recorder"):
            live.drive(drive, [folder])


def failing(script, original=live.commands):
    return lambda *a: (["sh", "-c", script], original(*a)[1])


def test_missing_disk_is_skipped_and_never_created(drive, tmp_path, monkeypatch):
    monkeypatch.setattr(Fake, "times", (4.0,))
    disk, card = tmp_path / "disk" / "drives", tmp_path / "card"
    live.drive(drive, [disk, card])
    assert not disk.parent.exists()
    (out,) = card.glob("drive-*")
    assert (out / "clip-0001.mkv").exists()
    (problem,) = json.loads((out / "live.json").read_text())["storage_problems"]
    assert "missing" in problem
    # With the disk connected, nothing goes to the card.
    disk.mkdir(parents=True)
    live.drive(drive, [disk, card])
    (used,) = disk.glob("drive-*")
    assert (used / "clip-0001.mkv").exists() and list(card.glob("drive-*")) == [out]
    assert not json.loads((used / "live.json").read_text())["storage_problems"]
    assert not list(disk.glob(".probe"))


@pytest.mark.parametrize("failure", ["error", "full"])
def test_failing_disk_hands_the_clip_to_the_card(tmp_path, monkeypatch, failure):
    disk, card = tmp_path / "disk", tmp_path / "card"
    disk.mkdir()
    working = [True]

    def join(parts, partial):
        if partial.parent == disk and failure == "error" and not working[0]:
            raise OSError(5, "Input/output error")
        partial.write_bytes(b"video")

    def space(folder):
        full = folder == disk and failure == "full" and not working[0]
        return namedtuple("usage", "free")(0 if full else 1e12)

    monkeypatch.setattr(live, "join", join)
    monkeypatch.setattr(shutil, "disk_usage", space)
    recorder = live.Recorder(disk, tmp_path, [card])
    parts = [(tmp_path / "0.mkv", 0.0, 2.0)]
    recorder.write(parts, [], 100.0)
    working[0] = False
    recorder.write(parts, [], 102.0)
    # The disk is back, but one drive does not jump between them.
    working[0] = True
    recorder.write(parts, [], 104.0)
    names = lambda folder: sorted(p.name for p in folder.glob("*.mkv"))
    assert names(disk) == ["clip-0001.mkv"]
    assert names(card) == ["clip-0002.mkv", "clip-0003.mkv"]
    assert len(recorder.problems) == 1 and not recorder.skipped
    # Without another folder, an error ends the recording instead of being hidden.
    if failure == "error":
        working[0] = False
        with pytest.raises(OSError):
            live.Recorder(disk, tmp_path).write(parts, [], 0.0)


def test_frozen_camera_ends_the_recording(tmp_path, monkeypatch):
    monkeypatch.setattr(live, "Watcher", Fake)
    monkeypatch.setattr(Fake, "times", (0.5,))
    monkeypatch.setattr(live, "STALL", 2)
    monkeypatch.setattr(shutil, "which", lambda _: "/bin/rpicam-vid")
    # One second of video, then silence while the camera program keeps running.
    script = "head -c 93312000 /dev/zero; exec sleep 60"
    monkeypatch.setattr(live, "commands", failing(script))
    begun = time.monotonic()
    with pytest.raises(ValueError, match="for 2 seconds"):
        live.run(None, tmp_path / "out")
    assert time.monotonic() - begun < 15
    # What was recorded before that is kept.
    clip = json.loads((tmp_path / "out" / "clip-0001.json").read_text())
    assert scan(tmp_path / "out" / clip["file"])["frames"] >= 25
    result = json.loads((tmp_path / "out" / "live.json").read_text())
    assert result["ended"] == "unexpectedly"


def test_power_cut_while_saving(tmp_path):
    def interrupted(name, record, **files):
        out = tmp_path / name
        out.mkdir()
        for suffix, data in files.items():
            (out / f"clip-0001.{suffix}").write_bytes(data)
        if record is not None:
            (out / "clip-0001.json").write_text(record)
        return out

    good = hashlib.sha256(b"video").hexdigest()
    record = json.dumps({"file": "clip-0001.mkv", "sha256": good})
    # The record was written, but the clip had not received its name yet.
    ready = interrupted("drive-1", record, part=b"video")
    # The clip was still being joined.
    joining = interrupted("drive-2", None, part=b"vid", txt=b"file")
    # Compression was cut off. The original has to stay.
    shrinking = interrupted("drive-3", record, mkv=b"video", part=b"sma")
    # These do not add up, so nothing is touched.
    damaged = interrupted("drive-4", record, part=b"other")
    broken = interrupted("drive-5", "", part=b"video")
    unrelated = interrupted("notes", None, txt=b"mine")
    live.tidy(tmp_path)
    names = lambda out: sorted(p.name for p in out.iterdir())
    assert names(ready) == ["clip-0001.json", "clip-0001.mkv"]
    assert (ready / "clip-0001.mkv").read_bytes() == b"video"
    assert not joining.exists()
    assert names(shrinking) == ["clip-0001.json", "clip-0001.mkv"]
    for out in (damaged, broken):
        assert names(out) == ["clip-0001.json", "clip-0001.part"]
    assert names(unrelated) == ["clip-0001.txt"]


def test_power_cut_after_compressing(tmp_path):
    (tmp_path / "clip-0001.mkv").write_bytes(b"large")
    small = tmp_path / "clip-0001.mp4"
    small.write_bytes(b"small")
    record = {"file": small.name, "sha256": "0"}
    (tmp_path / "clip-0001.json").write_text(json.dumps(record))
    with pytest.raises(ValueError, match="changed"):
        live.compress(tmp_path)
    assert (tmp_path / "clip-0001.mkv").exists()
    record["sha256"] = checksum(small)
    (tmp_path / "clip-0001.json").write_text(json.dumps(record))
    live.compress(tmp_path)
    assert not (tmp_path / "clip-0001.mkv").exists() and small.exists()


def test_leftover_buffers_are_removed(tmp_path):
    ended = subprocess.Popen(["true"])
    ended.wait()
    old = tmp_path / f"dashcam-{ended.pid}-abc"
    used = tmp_path / f"dashcam-{os.getpid()}-abc"
    other = tmp_path / "dashcam-notes-abc"
    for path in (old, used, other):
        path.mkdir()
    live.sweep(tmp_path)
    assert not old.exists() and used.exists() and other.exists()


def test_clock_needs_network_or_a_running_chip(monkeypatch):
    files = {}

    class Files(type(Path())):
        def exists(self):
            return str(self) in files

        def read_text(self):
            if str(self) not in files:
                raise FileNotFoundError
            return files[str(self)]

    monkeypatch.setattr(live, "Path", Files)
    assert live.clock() == "unverified"
    chip = "/sys/class/rtc/rtc0/since_epoch"
    # The chip lost power and counts from 1970 again.
    files[chip] = "95\n"
    assert live.clock() == "unverified"
    files[chip] = f"{int(time.time())}\n"
    assert live.clock() == "hardware"
    files["/run/systemd/timesync/synchronized"] = ""
    assert live.clock() == "network"


def test_messages_reach_the_service_manager(tmp_path, monkeypatch):
    live.notify("READY=1")  # Nobody listens outside a service.
    # Socket paths have a short limit, so this one is relative.
    monkeypatch.chdir(tmp_path)
    with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as s:
        try:
            s.bind("notify")
        except PermissionError:
            pytest.skip("Local connections are blocked")
        s.settimeout(5)
        monkeypatch.setenv("NOTIFY_SOCKET", "notify")
        live.notify("READY=1")
        assert s.recv(100) == b"READY=1"


def test_recorder_reports_that_it_works(drive, tmp_path, monkeypatch):
    sent = []
    monkeypatch.setattr(live, "notify", sent.append)
    live.run(drive, tmp_path / "out")
    assert sent[0] == "READY=1" and sent[-1] == "STOPPING=1"
    assert set(sent[1:-1]) == {"WATCHDOG=1"}


def test_service_file():
    text = recorder_service.unit(
        "/home/me/popo", "/home/me/popo/.venv/bin/python", "me"
    )
    assert "ExecStart=/home/me/popo/.venv/bin/python -m dashcam live --drives" in text
    assert "IPAddressDeny=any" in text and "User=me\n" in text
    folders = ("/mnt/clips/drives", "runs/drives")
    text = recorder_service.unit("/home/me/popo", "/usr/bin/python3", "me", folders)
    assert "--drives /mnt/clips/drives runs/drives --weights" in text
    assert "WantsMountsFor=/mnt/clips/drives /home/me/popo/runs/drives\n" in text
    with pytest.raises(ValueError):
        recorder_service.unit("/home/my files/popo", "/usr/bin/python3", "me")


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
    size = list(screen.SIZE)
    for source, files, shape, message in [
        ("other", good, size, "mismatch"),
        ("abc", {"model.bin": "0"}, size, "mismatch"),
        ("abc", good, [544, 960], "size has changed"),
    ]:
        data = {"source_sha256": source, "files": files, "size": shape}
        record.write_text(json.dumps(data))
        with pytest.raises(ValueError, match=message):
            screen.converted(tmp_path, "abc")
