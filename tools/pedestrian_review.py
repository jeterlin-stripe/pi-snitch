"""Render sampled pedestrian detections for manual review of missed events."""

import argparse
import json
import subprocess
from pathlib import Path

import cv2 as cv
import numpy as np

from dashcam.media import frames, scan
from dashcam.model import checksum
from dashcam.paint import draw_paint


def panel(frame, t, obs):
    h, w = frame.shape[:2]
    scale = min(1440 / w, 810 / h)
    width, height = round(w * scale), round(h * scale)
    view = np.full((912, 1440, 3), (31, 24, 19), np.uint8)
    x0, y0 = (1440 - width) // 2, 51 + (810 - height) // 2
    view[y0 : y0 + height, x0 : x0 + width] = cv.resize(
        frame, (width, height), interpolation=cv.INTER_AREA
    )

    def point(x, y):
        return int(x * scale) + x0, int(y * scale) + y0

    def label(text, pos, color, size=0.65):
        cv.putText(
            view, text, pos, cv.FONT_HERSHEY_DUPLEX, size, (18, 16, 12), 4, cv.LINE_AA
        )
        cv.putText(view, text, pos, cv.FONT_HERSHEY_DUPLEX, size, color, 1, cv.LINE_AA)

    green, orange, cyan, white = (
        (110, 255, 90),
        (0, 172, 255),
        (255, 245, 10),
        (245, 245, 245),
    )
    any_bars = False
    for key, obj in obs.items():
        a, b, x, y = obj["box"]
        a, b, x, y = max(a, 0), max(b, 0), min(w - 1, x), min(h - 1, y)
        person = obj["kind"] == 0
        color = green if person else orange
        start = point(a, b)
        cv.rectangle(view, start, point(x, y), color, 2)
        if y - b >= 75:
            label(
                ("P" if person else "V") + key,
                (min(1360, start[0]), max(67, start[1] - 5)),
                color,
                0.52,
            )
        if person:
            cv.circle(view, point((a + x) / 2, y), 4, green, -1)
        if obj["bars"] or obj.get("paint"):
            any_bars = True
            draw_paint(view, obj, point)
    label(f"{t:05.2f} s    /    Manual review    /    10 Hz", (22, 34), white, 0.76)
    label(
        "Paint pattern found" if any_bars else "No four-bar pattern",
        (1090, 34),
        cyan if any_bars else white,
    )
    label("Person", (22, 894), green)
    label("Vehicle", (200, 894), orange)
    label("Possible crossing bars", (398, 894), cyan)
    label("Pink dashes = tracked paint    /    Track IDs", (842, 894), white, 0.61)
    return view


def render(src, run, stills):
    data = json.loads((run / "review.json").read_text())
    if checksum(src) != data["source_sha256"]:
        raise ValueError("Video mismatch")
    dest = run / "diagnostic.mp4"
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-n",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        "1440x912",
        "-r",
        "10",
        "-i",
        "pipe:0",
        "-an",
        "-c:v",
        "libx264",
        "-crf",
        "16",
        "-pix_fmt",
        "yuv420p",
        str(dest),
    ]
    marked = 0
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        for (t, obs), (actual, frame, _) in zip(
            data["detections"], frames(src, 10), strict=True
        ):
            if abs(t - actual) > 1e-5:
                raise ValueError("Timestamps differ")
            view = panel(frame, t, obs)
            proc.stdin.write(view.tobytes())
            marked += int(any(v["bars"] or v.get("paint") for v in obs.values()))
            if round(t, 2) in stills and not cv.imwrite(
                str(run / f"sample-{t:.2f}.png"), view
            ):
                raise OSError("Failed to write still")
    if proc.returncode or scan(dest)["frames"] != len(data["detections"]):
        raise ValueError("Incomplete review")
    with (run / "report.md").open("a") as report:
        report.write(
            f"\n[Diagnostic replay](diagnostic.mp4) · {marked} samples with detected or tracked markings.\n"
        )
    print(dest, marked, "samples with paint", len(data["detections"]), "total")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("src", type=Path)
    parser.add_argument("run", type=Path)
    parser.add_argument("--stills", nargs="*", type=float, default=[])
    args = parser.parse_args()
    render(args.src.resolve(), args.run, set(args.stills))
