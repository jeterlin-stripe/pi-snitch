"""Record continuously and keep only the clips around possible events.

One process writes short segments and passes small frames to the screen.
Recording never waits for detection. A slow computer skips samples instead.

Frames are stored as separate JPEG pictures. A Raspberry Pi 5 has no video encoder,
and H.264 at 1080p would leave too little time for detection. `compress` converts
the saved clips afterwards.
"""

import fcntl
import json
import os
import secrets
import shutil
import signal
import socket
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
from .media import scan
from .model import checksum
from .screen import AFTER, BEFORE, Watcher

SEGMENT = 2
# Longest clip in seconds. Constant triggers continue in the next clip. A power cut
# loses the open clip, so this also limits the loss.
LONGEST = 30
# Give up on a camera that delivers nothing for this many seconds.
STALL = 15
# Seconds between updates of the status file.
STATUS = 60
# Stop saving clips when less than this many bytes remain.
RESERVE = 1_000_000_000
# Analysis frame size. Recordings keep the full camera resolution.
WIDTH, HEIGHT = 960, 540
SMALL = f"scale={WIDTH}:{HEIGHT}:flags=fast_bilinear"


def settle(folder):
    """Make new names in a folder survive a power cut."""
    handle = os.open(folder, os.O_RDONLY)
    try:
        os.fsync(handle)
    finally:
        os.close(handle)


def store(path, data):
    """Write JSON so that a power cut leaves the old file or the new one."""
    partial = path.with_suffix(".tmp")
    with partial.open("w") as f:
        f.write(json.dumps(data, indent=2, allow_nan=False) + "\n")
        f.flush()
        os.fsync(f.fileno())
    partial.replace(path)
    settle(path.parent)


def clock():
    """Return what vouches for the system time: network, hardware or unverified.

    Without its battery, the Raspberry Pi clock chip restarts far in the past. Linux
    then continues from the last time it saved, so the two disagree.
    """
    if Path("/run/systemd/timesync/synchronized").exists():
        return "network"
    try:
        chip = int(Path("/sys/class/rtc/rtc0/since_epoch").read_text())
    except (OSError, ValueError):
        return "unverified"
    return "hardware" if abs(chip - time.time()) < 5 else "unverified"


def notify(state):
    """Tell systemd that the recorder works. Does nothing outside a service."""
    address = os.environ.get("NOTIFY_SOCKET")
    if address:
        with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as s:
            s.sendto(state.encode(), address.replace("@", "\0", 1))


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
        self.stalled = False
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
                arrived = self.ready.wait_for(
                    lambda: self.frames or self.ended, timeout=STALL
                )
                self.stalled = not arrived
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


def join(parts, partial):
    """Join (path, start, end) segments and wait until the file is on the card."""
    listing = partial.with_suffix(".txt")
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
    except BaseException:
        partial.unlink(missing_ok=True)
        raise
    finally:
        listing.unlink()


class Recorder:
    """Save intervals from the rolling segments and delete the rest."""

    def __init__(self, out, buffer, spares=(), problems=()):
        self.out = out
        # Folders that take over when saving fails.
        self.spares = list(spares)
        self.problems = list(problems)
        # System time at the start of the video. Following the newest frame corrects
        # for a slow camera start, frame rate drift and a late clock update.
        self.started = time.time()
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
        if not final:
            self.started = time.time() - now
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
                at = self.started + a
                self.jobs.append((a, self.saver.submit(self.write, parts, inside, at)))
        if final:
            self.saver.shutdown()
        while self.jobs and self.jobs[0][1].done():
            self.jobs.popleft()[1].result()
        starts = [a for a, _ in [*self.waiting, *self.jobs]]
        first = min([self.keeper.needed(now), *starts])
        self.segments.drop(float("inf") if final else first - SEGMENT)

    def write(self, *clip):
        """Save one clip. If that fails, save it in the next folder instead."""
        while True:
            try:
                if shutil.disk_usage(self.out).free >= RESERVE:
                    return self.put(*clip)
                problem = "Not enough space to save a clip"
                if not self.spares:
                    self.skipped += 1
                    print(problem, flush=True)
                    return None
            except (OSError, subprocess.CalledProcessError) as exc:
                if not self.spares:
                    raise
                problem = f"Saving failed: {exc}"
            self.problems.append(f"{self.out}: {problem}")
            self.out = self.spares.pop(0)
            self.out.mkdir(parents=True, exist_ok=True)
            print(f"{problem}. Continuing in {self.out}", flush=True)

    def put(self, parts, triggers, at):
        path = self.out / f"clip-{len(self.clips) + 1:04d}.mkv"
        partial = path.with_suffix(".part")
        join(parts, partial)
        clip = {
            "file": path.name,
            "sha256": checksum(partial),
            "bytes": partial.stat().st_size,
            "start_s": round(parts[0][1], 3),
            "end_s": round(parts[-1][2], 3),
            "started_at": round(at, 3),
            "clock": clock(),
            "reasons": sorted({z["reason"] for z in triggers}),
            "triggers": triggers,
        }
        # With the record written first, `tidy` can finish an interrupted rename.
        store(path.with_suffix(".json"), clip)
        partial.rename(path)
        settle(self.out)
        self.clips.append(clip)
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
        small = path.with_suffix(".mp4")
        if clip["file"] == small.name:
            # A power cut came after the smaller version was recorded.
            if checksum(small) != clip["sha256"]:
                raise ValueError(f"{small.name} changed after it was saved")
            path.unlink()
            continue
        if checksum(path) != clip["sha256"]:
            raise ValueError(f"{path.name} changed after it was saved")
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
        with partial.open("rb") as f:
            os.fsync(f.fileno())
        partial.rename(small)
        recorded = {k: clip[k] for k in ("file", "sha256", "bytes")}
        clip |= {
            "file": small.name,
            "sha256": checksum(small),
            "bytes": small.stat().st_size,
            "recorded": recorded,
        }
        store(record, clip)
        path.unlink()
        print(f"Compressed {small.name} · {small.stat().st_size / 1e6:.0f} MB")


def sweep(folder):
    """Remove rolling recordings left in memory by a recorder that was killed."""
    for path in folder.glob("dashcam-*-*"):
        try:
            os.kill(int(path.name.split("-")[1]), 0)
        except ProcessLookupError:
            shutil.rmtree(path, ignore_errors=True)
        except (ValueError, PermissionError):
            pass


def tidy(folder):
    """Clean up after a power cut. Complete clips are finished, never deleted."""
    for out in sorted(folder.glob("drive-*")):
        try:
            for record in out.glob("clip-*.json"):
                recover(record)
            for pattern in ("*.part", "*.txt", "*.tmp"):
                for path in out.glob(pattern):
                    path.unlink()
            if not any(out.iterdir()):
                out.rmdir()
        except (OSError, ValueError, KeyError, TypeError) as exc:
            # An old problem must not keep a new drive from being recorded.
            print(f"Left {out.name} as it is: {exc}", flush=True)


def recover(record):
    """Give a complete clip its name if the power went out just before that."""
    clip = json.loads(record.read_text())
    path, partial = record.with_name(clip["file"]), record.with_suffix(".part")
    if path.exists() or not partial.exists():
        return
    if checksum(partial) != clip["sha256"]:
        raise ValueError(f"{partial.name} does not match its record")
    partial.rename(path)
    print(f"Recovered {path.name} in {record.parent.name}", flush=True)


def usable(folder):
    """Return whether a folder accepts files and has room for clips."""
    probe = folder / ".probe"
    try:
        with probe.open("w") as f:
            f.write("test")
            f.flush()
            os.fsync(f.fileno())
        probe.unlink()
        return shutil.disk_usage(folder).free >= RESERVE
    except OSError:
        return False


def drive(source, folders, *options):
    """Record into a new folder for each start, as an unattended service does.

    `folders` are in order of preference. The last one has to work and is created if
    needed. The others are skipped if they are missing, such as a disk that is not
    connected, and never created. Otherwise an empty mount point would be filled.
    """
    *preferred, last = (f.expanduser() for f in folders)
    last.mkdir(parents=True, exist_ok=True)
    with (last / ".lock").open("w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError("Another recorder is using this folder") from None
        problems = []
        places = []
        for folder in preferred:
            if usable(folder):
                places.append(folder)
            else:
                problems.append(f"{folder} was missing, full or not writable")
                print(problems[-1], flush=True)
        places.append(last)
        for folder in places:
            tidy(folder)
        # The clock may repeat a time, so the name needs a random part.
        name = f"drive-{time.strftime('%Y%m%d-%H%M%S')}-{secrets.token_hex(2)}"
        first, *spares = (folder / name for folder in places)
        try:
            run(source, first, *options, spares=spares, problems=problems)
        finally:
            if first.is_dir() and not any(first.iterdir()):
                first.rmdir()


def temperature():
    try:
        text = Path("/sys/class/thermal/thermal_zone0/temp").read_text()
        return round(int(text) / 1000, 1)
    except (OSError, ValueError):
        return None


def run(
    source,
    out,
    hz=10,
    center=0.5,
    weights=None,
    fps=30,
    *,
    spares=(),
    problems=(),
):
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
    place = memory() or out
    sweep(place)
    buffer = Path(tempfile.mkdtemp(prefix=f"dashcam-{os.getpid()}-", dir=place))
    supply, record = commands(source, buffer, hz, fps)
    stop = threading.Event()
    before = {s: signal.signal(s, lambda *_: stop.set()) for s in STOP}
    # Separate sessions keep Ctrl-C from ending the recording half written.
    options = {"stdout": subprocess.PIPE, "start_new_session": True}
    feed = subprocess.Popen(supply, stdin=subprocess.DEVNULL, **options)
    proc = subprocess.Popen(record, stdin=feed.stdout, **options)
    feed.stdout.close()
    source_of_frames = Latest(proc.stdout, hz)
    recorder = Recorder(out, buffer, spares, problems)
    work = []
    hottest = None
    t = 0.0

    def status(ended):
        offered = source_of_frames.offered
        ms = np.array(work) * 1000
        clips = list(recorder.clips)
        result = {
            "started_at": round(recorder.started, 3),
            "clock": clock(),
            "ended": ended,
            "duration_s": round(offered / hz, 1),
            "kept_s": round(sum(c["end_s"] - c["start_s"] for c in clips), 1),
            "clips": len(clips),
            "clips_skipped_for_space": recorder.skipped,
            "samples_offered": offered,
            "samples_checked": len(work),
            "checked_per_second": round(len(work) / (t + 1 / hz), 2),
            "work_ms": {
                "median": round(float(np.median(ms)), 1),
                "p95": round(float(np.percentile(ms, 95)), 1),
            },
            "hottest_c": hottest,
            "storage_problems": list(recorder.problems),
        }
        try:
            store(recorder.out / "live.json", result)
        except OSError as exc:
            # The next clip moves the recording to another folder.
            print(f"Could not update live.json: {exc}", flush=True)
        return result

    updated = float("-inf")
    try:
        for t, frame in source_of_frames:
            begun = time.perf_counter()
            reasons, _ = watcher.step(t, frame)
            recorder.step(t, reasons)
            work.append(time.perf_counter() - begun)
            if len(work) % 50 == 0:
                hottest = max(filter(None, (hottest, temperature())), default=None)
            notify("WATCHDOG=1" if len(work) > 1 else "READY=1")
            if time.monotonic() - updated > STATUS:
                # If the power goes, this shows how far the drive got.
                updated = time.monotonic()
                recorder.saver.submit(status, False)
            if stop.is_set():
                break
    finally:
        notify("STOPPING=1")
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
    if not work:
        raise ValueError("No video arrived")
    stalled = source_of_frames.stalled
    failed = stalled or (not stop.is_set() and bool(code or source is None))
    print(json.dumps(status("unexpectedly" if failed else "normally"), indent=2))
    if stalled:
        raise ValueError(f"No video arrived for {STALL} seconds")
    if failed:
        raise ValueError("Recording stopped unexpectedly")


STOP = (signal.SIGINT, signal.SIGTERM)
