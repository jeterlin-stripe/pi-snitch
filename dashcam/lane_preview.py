"""Offline lane estimates, optionally using the unified analyzer's shared tracks."""

import json
import subprocess
from collections import Counter
from contextlib import contextmanager, nullcontext

import cv2 as cv
import numpy as np

from .lanes import LaneMap
from .media import frames, save, scan
from .model import checksum


def overlay(frame, row, tracks):
    h, w = frame.shape[:2]
    scale = min(960 / w, 540 / h)
    size = np.array([round(w * scale), round(h * scale)])
    offset = ([960, 540] - size) // 2

    def point(p):
        return tuple(np.rint(p * size + offset).astype(int))

    def label(text, pos):
        x, y = pos
        anchor = (max(2, min(x, 955 - 10 * len(text))), max(16, min(y, 536)))
        for color, thickness in [((0, 0, 0), 3), ((255, 255, 255), 1)]:
            cv.putText(
                view,
                text,
                anchor,
                cv.FONT_HERSHEY_SIMPLEX,
                0.49,
                color,
                thickness,
                cv.LINE_AA,
            )

    view = np.zeros((540, 960, 3), np.uint8)
    x, y = offset
    view[y : y + size[1], x : x + size[0]] = cv.resize(
        frame, tuple(size), interpolation=cv.INTER_AREA
    )
    tint = view.copy()
    for lane in row["lanes"]:
        polygon = np.array([point(p) for p in lane["polygon"]], np.int32)
        cv.fillConvexPoly(
            tint, polygon, (195, 60, 245) if lane["estimated"] else (230, 160, 0)
        )
    cv.addWeighted(tint, 0.25, view, 0.75, 0, view)
    for lane in row["lanes"]:
        label(
            ("~" if lane["estimated"] else "") + lane["id"],
            point(np.mean(lane["polygon"], axis=0)),
        )
    for mark in row["boundaries"]:
        if not mark["confirmed"]:
            continue
        color = (0, 220, 255) if mark["color"] == "yellow" else (255, 255, 255)
        symbols = []
        for stripe in mark["stripes"]:
            a, b = map(point, stripe["points"])
            cv.line(view, a, b, (30, 30, 30), 5, cv.LINE_AA)
            cv.line(view, a, b, color, 2, cv.LINE_AA)
            symbols.append(
                {"solid": "S", "dashed": "D", "unknown": "?"}[stripe["pattern"]]
            )
        label(f"{mark['id']} {''.join(symbols)}", b)
    projected = {lane["id"] for lane in row["lanes"] if lane["estimated"]}
    for z in tracks:
        lane = row["vehicle_lanes"].get(str(int(z[4])))
        if lane:
            x, y = point([(z[0] + z[2]) / (2 * w), z[3] / h])
            cv.circle(view, (x, y), 5, (65, 245, 110), -1)
            prefix = "~" if lane in projected else ""
            label(f"#{int(z[4])} in {prefix}{lane}", (x + 6, y - 6))
    label(
        f"{row['time_s']:.3f} s    Fits only    S solid    D dashed    ? unclear    Blue = current    Pink = estimated",
        (12, 24),
    )
    return view


@contextmanager
def preview(out, digest, tracked=True):
    out.mkdir(parents=True, exist_ok=False)
    path = out / "preview.mp4"
    model = LaneMap()
    counts = Counter(
        samples=0,
        boundaries=0,
        pairs=0,
        lanes=0,
        assigned=0,
        estimated=0,
        estimated_assignments=0,
    )
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-v",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        "960x540",
        "-r",
        "10",
        "-i",
        "pipe:0",
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "18",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(path.resolve()),
    ]
    with (
        (out / "lanes.jsonl").open("x") as log,
        subprocess.Popen(cmd, stdin=subprocess.PIPE) as encoder,
    ):

        def observe(t, frame, tracks):
            row = model.update(t, frame, tracks)
            marks = [b for b in row["boundaries"] if b["confirmed"]]
            counts["samples"] += 1
            counts["boundaries"] += bool(marks)
            counts["pairs"] += any(len(b["stripes"]) == 2 for b in marks)
            counts["lanes"] += bool(row["lanes"])
            counts["assigned"] += any(row["vehicle_lanes"].values())
            inferred = {l["id"] for l in row["lanes"] if l["estimated"]}
            counts["estimated"] += bool(inferred)
            counts["estimated_assignments"] += bool(
                inferred.intersection(row["vehicle_lanes"].values())
            )
            print(json.dumps(row, allow_nan=False), file=log)
            encoder.stdin.write(overlay(frame, row, tracks).tobytes())

        yield observe
    if (
        encoder.returncode
        or not counts["samples"]
        or scan(path)["frames"] != counts["samples"]
    ):
        raise ValueError("Incomplete lane preview")
    save(
        out / "coverage.json",
        {"source_sha256": digest, "tracked": tracked, "frames": counts},
    )
    mode = (
        "Shared tracks mask objects and supply vehicle positions."
        if tracked
        else "Paint only. Object masking and vehicle assignment are disabled."
    )
    (out / "report.md").write_text(f"""# Experimental lane preview

[Video](preview.mp4) · [Source times and geometry](lanes.jsonl) · [Coverage](coverage.json)

{mode} The video plays at 10 samples per second. Use the displayed source time for review.

Of {counts["samples"]} sampled frames, {counts["boundaries"]} had a repeated boundary fit,
{counts["pairs"]} had a repeated stripe pair and {counts["lanes"]} had a possible lane.
{counts["assigned"]} had at least one vehicle assignment. These totals include
{counts["estimated"]} frames with a projected lane and {counts["estimated_assignments"]} with an assignment to one.

Lines show fitted spans including gaps. Letters describe each stripe from left to right.
S means apparently solid, D means dashed and ? means unclear. Blue areas lie between
two current fits. Pink areas marked ~ project a prior lane for up to 0.30 seconds.
Green dots mark assigned box midpoints at ground level in the image.
These estimates cannot establish lane use, travel direction or a violation.
""")


def run(src, out, analysis=None):
    src = src.expanduser().resolve()
    if not src.is_file():
        raise ValueError("Choose one local video file")
    digest = checksum(src)
    if analysis:
        summary = json.loads((analysis / "summary.json").read_text())
        if summary["source_sha256"] != digest:
            raise ValueError("Analysis belongs to a different recording")
    cache = (analysis / "tracks.jsonl").open() if analysis else nullcontext()
    with (
        cache as tracks,
        preview(out.expanduser(), digest, analysis is not None) as observe,
    ):
        for t, frame, _ in frames(src, 10):
            boxes = []
            if tracks is not None:
                line = next(tracks, None)
                if line is None:
                    raise ValueError("Missing track sample")
                stamp, boxes = json.loads(line)
                if stamp != t:
                    raise ValueError("Track timestamps do not match")
            observe(t, frame, boxes)
        if tracks is not None and next(tracks, None) is not None:
            raise ValueError("Extra track samples")
    print(out / "report.md")
