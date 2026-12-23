"""Offline lane estimates, optionally using the unified analyzer's shared tracks."""

import itertools
import json
import subprocess
from collections import Counter
from contextlib import contextmanager
from dataclasses import asdict

import cv2 as cv
import numpy as np

from .lanes import LaneMap, estimate_view
from .media import frames, save, scan
from .model import checksum


def overlay(frame, row, tracks, view=None):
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
                canvas,
                text,
                anchor,
                cv.FONT_HERSHEY_SIMPLEX,
                0.49,
                color,
                thickness,
                cv.LINE_AA,
            )

    canvas = np.zeros((540, 960, 3), np.uint8)
    x, y = offset
    canvas[y : y + size[1], x : x + size[0]] = cv.resize(
        frame, tuple(size), interpolation=cv.INTER_AREA
    )
    if view:
        a, b = point([0, view.horizon]), point([1, view.horizon])
        cv.line(canvas, a, b, (150, 150, 150), 1, cv.LINE_AA)
        label("Estimated horizon", (a[0] + 12, a[1] - 5))
    tint = canvas.copy()
    for lane in row["lanes"]:
        polygon = np.array([point(p) for p in lane["polygon"]], np.int32)
        cv.fillConvexPoly(
            tint, polygon, (195, 60, 245) if lane["estimated"] else (230, 160, 0)
        )
    cv.addWeighted(tint, 0.25, canvas, 0.75, 0, canvas)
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
            cv.line(canvas, a, b, (30, 30, 30), 5, cv.LINE_AA)
            cv.line(canvas, a, b, color, 2, cv.LINE_AA)
            symbols.append(
                {"solid": "S", "dashed": "D", "unknown": "?"}[stripe["pattern"]]
            )
        label(f"{mark['id']} {''.join(symbols)}", b)
    projected = {lane["id"] for lane in row["lanes"] if lane["estimated"]}
    for z in tracks:
        lane = row["vehicle_lanes"].get(str(int(z[4])))
        if lane:
            x, y = point([(z[0] + z[2]) / (2 * w), z[3] / h])
            cv.circle(canvas, (x, y), 5, (65, 245, 110), -1)
            prefix = "~" if lane in projected else ""
            label(f"#{int(z[4])} in {prefix}{lane}", (x + 6, y - 6))
    label(
        f"{row['time_s']:.3f} s    Fits only    S solid    D dashed    ? unclear    Blue = current    Pink = estimated",
        (12, 24),
    )
    return canvas


@contextmanager
def preview(out, digest, tracked=True, view=None):
    out.mkdir(parents=True, exist_ok=False)
    path = out / "preview.mp4"
    model = LaneMap(view)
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
            encoder.stdin.write(overlay(frame, row, tracks, view).tobytes())

        yield observe
    if (
        encoder.returncode
        or not counts["samples"]
        or scan(path)["frames"] != counts["samples"]
    ):
        raise ValueError("Incomplete lane preview")
    save(
        out / "coverage.json",
        {
            "source_sha256": digest,
            "tracked": tracked,
            "view": asdict(view) if view else None,
            "frames": counts,
        },
    )
    mode = (
        "Shared tracks mask objects and supply vehicle positions."
        if tracked
        else "Paint only. Object masking and vehicle assignment are disabled."
    )
    geometry = (
        f"Cars place the horizon at {view.horizon:.0%} of image height. Lanes must converge there and be 1.3 to 2.5 car widths wide."
        if view
        else "**Lane detection was off.** Too few cars of different sizes appeared together to estimate the horizon, or they disagreed. Only paint is shown."
    )
    (out / "report.md").write_text(f"""# Experimental lane preview

[Video](preview.mp4) · [Source times and geometry](lanes.jsonl) · [Coverage](coverage.json)

{mode} The video plays at 10 samples per second. Use the displayed source time for review.

{geometry}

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


def render(src, out, digest, cache=None):
    """Replay a recording against finished tracks, which supply the horizon."""
    rows = None
    if cache:
        rows = [json.loads(line) for line in cache.read_text().splitlines()]
    stream = frames(src, 10)
    first = next(stream)
    h, w = first[1].shape[:2]
    view = estimate_view(rows, w, h) if rows else None
    with preview(out, digest, rows is not None, view) as observe:
        count = 0
        for t, frame, _ in itertools.chain([first], stream):
            boxes = []
            if rows is not None:
                if count == len(rows):
                    raise ValueError("Missing track sample")
                stamp, boxes = rows[count]
                if stamp != t:
                    raise ValueError("Track timestamps do not match")
            count += 1
            observe(t, frame, boxes)
        if rows is not None and count != len(rows):
            raise ValueError("Extra track samples")


def run(src, out, analysis=None):
    src = src.expanduser().resolve()
    if not src.is_file():
        raise ValueError("Choose one local video file")
    digest = checksum(src)
    if analysis:
        summary = json.loads((analysis / "summary.json").read_text())
        if summary["source_sha256"] != digest:
            raise ValueError("Analysis belongs to a different recording")
    out = out.expanduser()
    render(src, out, digest, analysis / "tracks.jsonl" if analysis else None)
    print(out / "report.md")
