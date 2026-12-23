import json
import struct
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np

from tools.inventory import clips, probe

from .model import checksum


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def frames(path, hz=0, offset=0, stop=0):
    """Read one upright BGR frame at a time from the isolated decoder."""
    header = struct.Struct("<ddII")
    cmd = [
        sys.executable,
        "-m",
        "dashcam.decoder",
        str(Path(path).resolve()),
        str(hz),
        str(offset),
        str(stop),
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE)
    try:
        while data := proc.stdout.read(header.size):
            t, step, h, w = header.unpack(data)
            pixels = bytearray(h * w * 3)
            if proc.stdout.readinto(pixels) != len(pixels):
                raise ValueError("Truncated decoder output")
            yield t, np.frombuffer(pixels, np.uint8).reshape(h, w, 3), step
        if proc.wait():
            raise ValueError("Video decode failed")
    finally:
        if proc.poll() is None:
            proc.terminate()
        proc.stdout.close()
        proc.wait()


def scan(path):
    result = subprocess.run(
        [sys.executable, "-m", "dashcam.decoder", "scan", str(path)],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode:
        raise ValueError(result.stderr.strip() or "Video scan failed")
    return json.loads(result.stdout)


def frame_rate(path):
    """Average rate for replay clips. Measure it when the container has none."""
    top, bottom = map(int, probe(path)["avg_frame_rate"].split("/"))
    if top > 0 and bottom > 0:
        return Fraction(top, bottom)
    return Fraction(1 / scan(path)["median_step"]).limit_denominator(1001)


def scan_native(path):
    from .decoder import native

    info = probe(path)
    last = None
    deltas = []
    for t, f in native(path):
        if last is not None:
            if t <= last:
                raise ValueError("Nonmonotone presentation time")
            deltas.append(t - last)
        last = t
    if last is None:
        raise ValueError("No frames")
    step = float(np.median(deltas)) if deltas else 0.04
    gaps = [
        [round(t - d, 6), round(t, 6)]
        for t, d in zip(np.cumsum(deltas), deltas)
        if d > max(0.25, 3 * step)
    ]
    return dict(
        info,
        rotation=f.rotation,
        frames=len(deltas) + 1,
        duration=last + (float(f.duration * f.time_base) or step),
        median_step=step,
        first_pts_s=float(f.time) - last,
        last_s=last,
        gaps=gaps,
        variable=any(abs(d - step) > 0.001 for d in deltas),
    )


def inspect(root, out):
    if out.suffix.lower() != ".json" or out.is_symlink() or out.exists():
        raise ValueError(
            "Choose a new .json manifest path to protect media and existing drive assignments"
        )
    records = []
    for path in clips(root):
        try:
            vid = checksum(path)[:20]
            records.append(
                dict(
                    path=str(path.resolve()),
                    video_id=vid,
                    drive=vid,
                    split="dev",
                    offset=0,
                    **scan(path),
                )
            )
        except (ValueError, OSError, subprocess.SubprocessError) as exc:
            records.append({"path": str(path), "error": str(exc)})
    save(out, records)
    print(len(records), "files,", sum("error" in r for r in records), "errors")
    if not records or any("error" in r for r in records):
        raise SystemExit(2)


def groups(records, split):
    drives = {}
    seen = set()
    splits = {}
    for r in records:
        if "error" in r:
            continue
        k = r["drive"]
        if splits.setdefault(k, r["split"]) != r["split"]:
            raise ValueError("Drive crosses splits")
        if r["video_id"] in seen:
            raise ValueError("Duplicate video")
        seen.add(r["video_id"])
        if split == r["split"]:
            drives.setdefault(k, []).append(r)
    for rows in drives.values():
        rows.sort(key=lambda r: r["offset"])
        end = 0
        for i, r in enumerate(rows):
            if abs(r["offset"] - end) > 0.001 or (
                i
                and (
                    not r.get("verified_continuous")
                    or any(
                        r[key] != rows[0][key]
                        for key in ("width", "height", "rotation")
                    )
                )
            ):
                raise ValueError(
                    "Unverified join or gap. Separate discontinuous segments."
                )
            end += r["duration"]
    if not drives:
        raise ValueError("No valid videos in split")
    return drives


def windows(events, start, end, pre, post):
    merged = []
    for e in sorted(events, key=lambda e: e["crossing_s"]):
        a, b = e["crossing_s"] - pre, e["settled_s"] + post
        e["truncated"] = a < start or b > end
        a, b = max(a, start), min(b, end)
        e["interval"] = [a, b]
        if merged and merged[-1][1] >= a:
            merged[-1][1] = max(merged[-1][1], b)
            merged[-1][2].append(e)
        else:
            merged.append([a, b, [e]])
    return merged


def export(rows, a, b, path):
    args = ["ffmpeg", "-nostdin", "-v", "error", "-xerror"]
    filters = []
    tolerance = 0
    for r in rows:
        lo = max(0, a - r["offset"])
        hi = min(r["duration"], b - r["offset"])
        if hi <= lo:
            continue
        i = len(filters)
        args += [
            "-protocol_whitelist",
            "file",
            "-format_whitelist",
            "mov,avi,matroska,mpegts,mpeg",
            "-i",
            r["path"],
        ]
        filters.append(
            f"[{i}:V:0]setpts=PTS-STARTPTS,trim=start={lo}:end={hi},setpts=PTS-STARTPTS[v{i}]"
        )
        tolerance += r["median_step"] * 2
    n = len(filters)
    filters.append("".join(f"[v{i}]" for i in range(n)) + f"concat=n={n}:v=1:a=0[out]")
    subprocess.run(
        args
        + [
            "-filter_complex",
            ";".join(filters),
            "-map",
            "[out]",
            "-an",
            "-map_metadata",
            "-1",
            "-fps_mode",
            "vfr",
            "-c:v",
            "libx264",
            "-crf",
            "18",
            "-preset",
            "veryfast",
            str(path),
        ],
        check=True,
    )
    info = scan(path)
    if info["gaps"] or abs(info["duration"] - (b - a)) > max(0.12, tolerance):
        raise ValueError(f"Clip context verification failed: {path}")
    return info["duration"]
