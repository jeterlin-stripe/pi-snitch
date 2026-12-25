"""Record continuously and keep only the clips around possible events.

One process writes short segments and passes small frames to the screen.
Recording never waits for detection. A slow computer skips samples instead.

Frames are stored as separate JPEG pictures. A Raspberry Pi 5 has no video encoder,
and H.264 at 1080p would leave too little time for detection. `compress` converts
the saved clips afterwards.
"""

import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from .encode import library
from .media import save, scan
from .model import checksum
from .screen import AFTER, BEFORE, Watcher

SEGMENT = 2
# Longest clip in seconds. Constant triggers continue in the next clip.
LONGEST = 60
# Stop saving clips when less than this many bytes remain.
RESERVE = 1_000_000_000
# Analysis frame size. Recordings keep the full camera resolution.
WIDTH, HEIGHT = 960, 540
SMALL = f"scale={WIDTH}:{HEIGHT}:flags=fast_bilinear"


class Keeper:
    """Turn trigger times into intervals to save, in order and without overlap."""

    def __init__(self):
        self.open = None
        self.saved = 0.0

    def add(self, t):
        a = max(self.saved, t - BEFORE)
        if self.open is None:
            self.open = [a, t + AFTER]
        else:
            self.open[1] = max(self.open[1], t + AFTER)

    def take(self, now, final=False):
        """Return the intervals that are complete at `now`."""
        done = []
        while self.open and (final or now >= min(self.open[1], self.open[0] + LONGEST)):
            a, b = self.open
            if final:
                b = min(b, now)
            cut = min(b, a + LONGEST)
            if cut > a:
                done.append((a, cut))
            self.saved = cut
            self.open = [cut, b] if b > cut else None
        return done

    def needed(self, now):
        """Return the earliest time that may still be saved."""
        return min(now - BEFORE, self.open[0]) if self.open else now - BEFORE


class Latest:
    """Hold the newest few frames so that a slow reader never blocks FFmpeg."""

    def __init__(self, stream, hz):
        self.stream, self.hz = stream, hz
        self.frames = deque(maxlen=2)
        self.ready = threading.Condition()
        self.offered = 0
        self.ended = False
        threading.Thread(target=self._fill, daemon=True).start()

    def _fill(self):
        size = WIDTH * HEIGHT * 3
        while True:
            data = self.stream.read(size)
            with self.ready:
                if len(data) < size:
                    self.ended = True
                    self.ready.notify()
                    return
                self.frames.append((self.offered / self.hz, data))
                self.offered += 1
                self.ready.notify()

    def __iter__(self):
        while True:
            with self.ready:
                self.ready.wait_for(lambda: self.frames or self.ended)
                if not self.frames:
                    return
                t, data = self.frames.popleft()
            yield t, np.frombuffer(data, np.uint8).reshape(HEIGHT, WIDTH, 3)


class Segments:
    """Follow the finished segments that have not been deleted."""

    def __init__(self, folder):
        self.folder = folder
        self.position = 0
        self.rows = []

    def update(self):
        # FFmpeg adds a line when it closes each file.
        path = self.folder / "segments.csv"
        if path.exists():
            with path.open("rb") as f:
                f.seek(self.position)
                for line in f:
                    if not line.endswith(b"\n"):
                        break
                    self.position += len(line)
                    name, a, b = line.decode().strip().split(",")
                    self.rows.append((self.folder / name, float(a), float(b)))
        return self.rows

    def drop(self, before):
        while self.rows and self.rows[0][2] < before:
            self.rows.pop(0)[0].unlink()


def commands(source, folder, hz, fps):
    """Return the command that supplies raw frames and the one that records them."""
    ffmpeg = ["ffmpeg", "-nostdin", "-v", "error"]
    if source is None:
        # Focus stays at infinity so that it cannot settle on the windshield.
        feed = ["rpicam-vid", "-n", "-t", "0", "--codec", "yuv420", "-o", "-"]
        feed += ["--width", "1920", "--height", "1080", "--framerate", str(fps)]
        feed += ["--autofocus-mode", "manual", "--lens-position", "0"]
    else:
        # Play at normal speed through the same path as the camera.
        fit = "scale=1920:1080:force_original_aspect_ratio=decrease"
        fit += f",pad=1920:1080:-1:-1,setsar=1,fps={fps}"
        feed = [*ffmpeg, "-protocol_whitelist", "file,pipe", "-re", "-i", str(source)]
        feed += ["-map", "0:V:0", "-vf", fit, "-pix_fmt", "yuv420p"]
        feed += ["-f", "rawvideo", "-"]
    if library():
        numbers = (1920, 1080, fps, hz, WIDTH, HEIGHT, SEGMENT)
        encode = [sys.executable, "-m", "dashcam.encode", str(folder)]
        return feed, encode + [str(n) for n in numbers]
    ffmpeg += ["-f", "rawvideo", "-pix_fmt", "yuv420p", "-video_size", "1920x1080"]
    ffmpeg += ["-framerate", str(fps), "-i", "-"]
    ffmpeg += ["-map", "0:V:0", "-an", "-map_metadata", "-1"]
    ffmpeg += ["-c:v", "mjpeg", "-q:v", "4", "-huffman", "default"]
    # The pixels stay in video range, and the files say so.
    ffmpeg += ["-strict", "unofficial", "-color_range", "tv"]
    ffmpeg += ["-f", "segment", "-segment_time", str(SEGMENT)]
    ffmpeg += ["-segment_format", "matroska", "-segment_list_type", "csv"]
    ffmpeg += ["-segment_list", str(folder / "segments.csv")]
    ffmpeg += [str(folder / "%07d.mkv")]
    ffmpeg += ["-map", "0:V:0", "-an", "-vf", f"fps={hz},{SMALL}"]
    ffmpeg += ["-pix_fmt", "bgr24", "-f", "rawvideo", "-"]
    return feed, ffmpeg


def join(parts, path):
    """Join (path, start, end) segments. The name appears when the clip is complete."""
    listing = path.with_suffix(".txt")
    partial = path.with_suffix(".part")
    # Stated durations keep the frame times increasing across joins.
    listing.write_text(
        "".join(f"file '{p.resolve()}'\nduration {b - a:.6f}\n" for p, a, b in parts)
    )
    try:
        subprocess.run(
            [
                *("ffmpeg", "-nostdin", "-v", "error", "-f", "concat", "-safe", "0"),
                *("-i", str(listing), "-map", "0:v:0", "-c", "copy"),
                *("-f", "matroska", str(partial)),
            ],
            check=True,
        )
        with partial.open("rb") as f:
            os.fsync(f.fileno())
        partial.rename(path)
    finally:
        listing.unlink()
        partial.unlink(missing_ok=True)


class Recorder:
    """Save intervals from the rolling segments and delete the rest."""

    def __init__(self, out, buffer, started):
        self.out, self.started = out, started
        self.segments = Segments(buffer)
        self.keeper = Keeper()
        self.waiting = []
        # Saving happens on another thread so that slow storage delays nothing.
        self.saver = ThreadPoolExecutor(1)
        self.jobs = deque()
        self.triggers = []
        self.clips = []
        self.skipped = 0

    def step(self, now, reasons, final=False):
        for reason, key in reasons:
            self.triggers.append(
                {"time_s": round(now, 3), "reason": reason, "track": key}
            )
        if reasons:
            self.keeper.add(now)
        rows = self.segments.update()
        recorded = rows[-1][2] if rows else 0
        self.waiting += self.keeper.take(recorded if final else now, final)
        while self.waiting and (final or self.waiting[0][1] <= recorded):
            a, b = self.waiting.pop(0)
            parts = [z for z in rows if z[2] > a and z[1] < b]
            if parts:
                a, b = parts[0][1], parts[-1][2]
                inside = [z for z in self.triggers if a <= z["time_s"] <= b]
                self.triggers = [z for z in self.triggers if z["time_s"] > b - BEFORE]
                self.jobs.append((a, self.saver.submit(self.write, parts, inside)))
        if final:
            self.saver.shutdown()
        while self.jobs and self.jobs[0][1].done():
            self.jobs.popleft()[1].result()
        starts = [a for a, _ in [*self.waiting, *self.jobs]]
        first = min([self.keeper.needed(now), *starts])
        self.segments.drop(float("inf") if final else first - SEGMENT)

    def write(self, parts, triggers):
        if shutil.disk_usage(self.out).free < RESERVE:
            self.skipped += 1
            print("Not enough space to save a clip", flush=True)
            return
        path = self.out / f"clip-{len(self.clips) + 1:04d}.mkv"
        join(parts, path)
        clip = {
            "file": path.name,
            "sha256": checksum(path),
            "bytes": path.stat().st_size,
            "start_s": round(parts[0][1], 3),
            "end_s": round(parts[-1][2], 3),
            "started_at": round(self.started + parts[0][1], 3),
            "reasons": sorted({z["reason"] for z in triggers}),
            "triggers": triggers,
        }
        self.clips.append(clip)
        save(path.with_suffix(".json"), clip)
        print(f"Saved {path.name} · {', '.join(clip['reasons'])}", flush=True)


def memory():
    """Return a folder held in memory, which spares the memory card, or None.

    Linux may empty /dev/shm when the user logs out, so it is not suitable.
    """
    try:
        mounts = Path("/proc/mounts").read_text().splitlines()
    except OSError:
        return None
    return (
        Path("/tmp")
        if any(z.split()[1:3] == ["/tmp", "tmpfs"] for z in mounts)
        else None
    )


def compress(folder):
    """Convert finished clips to H.264, keeping the JPEG version until it is safe."""
    for path in sorted(folder.glob("clip-*.mkv")):
        record = path.with_suffix(".json")
        if not record.is_file():
            continue
        clip = json.loads(record.read_text())
        if checksum(path) != clip["sha256"]:
            raise ValueError(f"{path.name} changed after it was saved")
        small = path.with_suffix(".mp4")
        partial = path.with_suffix(".part")
        subprocess.run(
            [
                *("ffmpeg", "-nostdin", "-v", "error", "-y", "-i", str(path)),
                *("-map", "0:v:0", "-c:v", "libx264", "-preset", "veryfast"),
                *("-crf", "18", "-pix_fmt", "yuv420p", "-color_range", "tv"),
                *("-fps_mode", "passthrough", "-movflags", "+faststart"),
                *("-f", "mp4", str(partial)),
            ],
            check=True,
        )
        before, after = scan(path), scan(partial)
        if (
            before["frames"] != after["frames"]
            or abs(before["duration"] - after["duration"]) > 0.05
        ):
            partial.unlink()
            raise ValueError(f"{path.name} was not converted completely")
        partial.rename(small)
        recorded = {k: clip[k] for k in ("file", "sha256", "bytes")}
        clip |= {
            "file": small.name,
            "sha256": checksum(small),
            "bytes": small.stat().st_size,
            "recorded": recorded,
        }
        save(record, clip)
        path.unlink()
        print(f"Compressed {small.name} · {small.stat().st_size / 1e6:.0f} MB")


def temperature():
    try:
        text = Path("/sys/class/thermal/thermal_zone0/temp").read_text()
        return round(int(text) / 1000, 1)
    except (OSError, ValueError):
        return None


def run(source, out, hz=10, center=0.5, weights=None, fps=30):
    if source is not None:
        source = source.expanduser().resolve()
        if not source.is_file():
            raise ValueError("Choose one local video file")
    if not 4 <= hz <= 30 or not 0 < center < 1:
        raise ValueError("Use 4 to 30 samples per second and a center between 0 and 1")
    if source is None and not shutil.which("rpicam-vid"):
        raise ValueError("No Raspberry Pi camera software found. Use --input instead")
    # Load the model first so that no driving is missed while it warms up.
    watcher = Watcher(center, weights)
    watcher.step(0.0, np.zeros((HEIGHT, WIDTH, 3), np.uint8))
    watcher.reset()
    out = out.expanduser()
    out.mkdir(parents=True, exist_ok=False)
    buffer = Path(tempfile.mkdtemp(prefix="dashcam-", dir=memory() or out))
    supply, record = commands(source, buffer, hz, fps)
    stop = threading.Event()
    before = {s: signal.signal(s, lambda *_: stop.set()) for s in STOP}
    started = time.time()
    # Separate sessions keep Ctrl-C from ending the recording half written.
    options = {"stdout": subprocess.PIPE, "start_new_session": True}
    feed = subprocess.Popen(supply, stdin=subprocess.DEVNULL, **options)
    proc = subprocess.Popen(record, stdin=feed.stdout, **options)
    feed.stdout.close()
    source_of_frames = Latest(proc.stdout, hz)
    recorder = Recorder(out, buffer, started)
    work = []
    hottest = None
    t = 0.0
    try:
        for t, frame in source_of_frames:
            begun = time.perf_counter()
            reasons, _ = watcher.step(t, frame)
            recorder.step(t, reasons)
            work.append(time.perf_counter() - begun)
            if len(work) % 50 == 0:
                hottest = max(filter(None, (hottest, temperature())), default=None)
            if stop.is_set():
                break
    finally:
        # Stop only the feed. FFmpeg then reaches the end of its input and closes
        # the last segment.
        feed.terminate()
        try:
            feed.wait(timeout=2)
        except subprocess.TimeoutExpired:
            feed.kill()
            feed.wait()
        try:
            code = proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            proc.kill()
            code = proc.wait()
        for s, handler in before.items():
            signal.signal(s, handler)
        recorder.step(t, [], final=True)
        shutil.rmtree(buffer, ignore_errors=True)
    offered = source_of_frames.offered
    ms = np.array(work or [0]) * 1000
    result = {
        "started_at": round(started, 3),
        "duration_s": round(offered / hz, 1),
        "kept_s": round(sum(c["end_s"] - c["start_s"] for c in recorder.clips), 1),
        "clips": len(recorder.clips),
        "clips_skipped_for_space": recorder.skipped,
        "samples_offered": offered,
        "samples_checked": len(work),
        "checked_per_second": round(len(work) / (t + 1 / hz), 2),
        "work_ms": {
            "median": round(float(np.median(ms)), 1),
            "p95": round(float(np.percentile(ms, 95)), 1),
        },
        "hottest_c": hottest,
    }
    save(out / "live.json", result)
    print(json.dumps(result, indent=2))
    if not offered:
        raise ValueError("No video arrived")
    if not stop.is_set() and (code or source is None):
        raise ValueError("Recording stopped unexpectedly")


STOP = (signal.SIGINT, signal.SIGTERM)
