"""Local review of the approach to a possible right turn on a 10 Hz track."""

import argparse
import json
import subprocess
from pathlib import Path

import cv2 as cv
import numpy as np

from dashcam.media import frames, save
from dashcam.right_turn import (
    assess,
    left_divider,
    position,
    relative_motion,
    right_mark,
)
from tools.car_review import label


def observations(video, rows, track):
    prev = None
    for (t, obs), (ts, im, _) in zip(rows, frames(video, 10), strict=True):
        if abs(t - ts) > 0.01:
            raise ValueError("Track timestamps mismatch")
        item = next((z for z in obs if z[4] == track and z[6] == 2), None)
        if item is None:
            prev = None
            continue
        h, w = im.shape[:2]
        box = list(map(round, np.clip(item[:4], 0, [w, h, w, h])))
        l, b, r, y = box
        if min(r - l, y - b) < 30:
            prev = None
            continue
        gray = cv.resize(cv.cvtColor(im, cv.COLOR_BGR2GRAY), (960, 540))
        scaled = np.array(box) * np.array([960 / w, 540 / h] * 2)
        flow = None
        if prev and 0 < t - prev[0] <= 0.16:
            flow = relative_motion(prev[1], gray, prev[2], scaled)
        prev = (t, gray, scaled)
        mark = right_mark(im, box)
        edge = left_divider(im, box, mark) if mark else None
        row = {"t": t, "box": box, "flow": flow, "mark": mark, "edge": edge}
        row["position"] = position(row)
        yield row


def draw(im, row, result):
    t = row["t"]
    l, b, r, y = row["box"]
    cv.rectangle(im, (l, b), (r - 1, y - 1), (60, 240, 90), 4)
    for key, color in (("mark", (255, 230, 0)), ("edge", (0, 190, 255))):
        line = row[key]
        if line:
            cv.line(im, tuple(line[:2]), tuple(line[2:4]), color, 6)
    point = row["position"]
    if point:
        edge = row["edge"]
        x = round(point["divider_x"])
        for j in range(0, point["projection_px"], 14):
            k = min(j + 7, point["projection_px"])
            cv.line(
                im,
                (round(x + j * edge[5]), y + j),
                (round(x + k * edge[5]), y + k),
                (0, 190, 255),
                3,
            )
        cv.circle(im, (x, y), 7, (0, 190, 255), -1)
        cv.drawMarker(
            im, (round(point["center_x"]), y), (255, 255, 255), cv.MARKER_CROSS, 22, 4
        )
    view = cv.resize(im, (1280, 720), interpolation=cv.INTER_AREA)
    view[:103] = (25, 25, 25)
    label(
        view,
        f"{t:.2f} s   |   Green: car     Orange: left divider     Cyan: right boundary",
        23,
        39,
    )
    if point:
        label(
            view,
            f"Box center (white) vs projected divider (dashed): {point['offset']:+.2f} lane widths   |   {point['state']}",
            23,
            82,
        )
    elif any(a <= t <= b for a, b in result.get("motion_runs", [])):
        label(
            view,
            "Rightward movement relative to background   |   Approach lane unverified",
            23,
            82,
        )
        cv.arrowedLine(view, (860, 75), (1050, 75), (60, 240, 90), 4)
    else:
        label(view, "Lane position unavailable   |   Both boundaries required", 23, 82)
    return view


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("video", type=Path)
    p.add_argument("tracks", type=Path)
    p.add_argument("track", type=int)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    rows = list(map(json.loads, args.tracks.read_text().splitlines()))
    items = list(observations(args.video, rows, args.track))
    if not items:
        raise ValueError("No matching car")
    render(args.video, args.track, args.out, items)


def render(video, track, out, items):
    out.mkdir(parents=True, exist_ok=False)
    result = assess(items)
    save(
        out / "measurements.json",
        {"track": track, "assessment": result, "samples": items},
    )
    by_time = {row["t"]: row for row in items}
    highlights = {}
    lines = [
        "# Right turn review · 右轉彎未先駛入外側車道",
        result["status"],
        f"Track {track} · [Replay](review.mp4) · [Measurements](measurements.json)",
    ]
    for key, title in (
        ("marking", "Possible right boundary (cyan)"),
        ("paired", "Possible left divider (orange) and right boundary (cyan)"),
        ("motion", "Rightward movement relative to background"),
    ):
        if key not in result:
            continue
        a, b = result[key]
        target = min(by_time, key=lambda t: abs((a + b) / 2 - t))
        highlights.setdefault(target, []).append(key)
        lines.append(f"[{title}]({key}.jpg) · {a:.2f}–{b:.2f} s")
    if "motion_runs" in result:
        lines.append(
            "Sustained rightward image movement relative to background: "
            + " and ".join(f"{a:.2f}–{b:.2f} s" for a, b in result["motion_runs"])
            + ". The first interval is a timing cue. Actual steering onset is unknown."
        )
    if "paired" in result:
        a, b = result["paired"]
        entries = [
            (r["t"], r["position"]) for r in items if a <= r["t"] <= b and r["position"]
        ]
        table = [
            "|Time (s)|Projected divider x (px)|Box center x (px)|Offset in lane widths|Box position|",
            "|---|---|---|---|---|",
        ]
        table.extend(
            f"|{t:.2f}|{p['divider_x']}|{p['center_x']}|{p['offset']:+.2f}|{p['state']}|"
            for t, p in entries
        )
        lines.append(
            "Solid lines show detected paint. Dashed orange projects the divider to the box base. The white cross marks the box center. Positive offsets point toward cyan. A box overlapping a projected line cannot establish wheel position."
        )
        lines.append("\n".join(table))
        lines.append(
            f"Median projected separation at the bottom of the car box is {result['median_width']:.2f} car box widths. Perspective, vehicle angle and nearby crosswalk paint can distort this estimate. It is not a physical lane width."
        )
    if "marking" in result:
        gap = result["motion"][0] - result.get("paired", result["marking"])[1]
        lines.append(
            f"The selected boundary evidence ends {gap:.2f} s before the selected rightward movement. Check for a change of lane in between."
        )
    lines.append(
        "Verify that the orange stripe separates lanes, that the space between orange and cyan is open to traffic in the same direction, and that the car begins turning before entering it. Exclude shoulder space, parked vehicles, turn pockets with special markings and crosswalk paint. Image motion alone cannot establish a turn. Indicator use is a separate question."
    )
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        "1280x720",
        "-r",
        "10",
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-crf",
        "16",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(out / "review.mp4"),
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as pipe:
        for t, im, _ in frames(video, 10):
            if t in by_time:
                view = draw(im, by_time[t], result)
            else:
                view = cv.resize(im, (1280, 720))
                view[:60] = 25
                label(view, f"{t:.2f} s   |   Selected car unavailable", 23, 40)
            for key in highlights.get(t, []):
                if not cv.imwrite(str(out / f"{key}.jpg"), view):
                    raise OSError("Still export failed")
            pipe.stdin.write(view.tobytes())
    if pipe.returncode:
        raise RuntimeError("Encoding failed")
    (out / "report.md").write_text("\n\n".join(lines) + "\n")
    print(result)


if __name__ == "__main__":
    main()
