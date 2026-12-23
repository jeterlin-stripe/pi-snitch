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


def prepare(frame):
    """Fit a frame to 960 x 540 and return it with its point and label helpers."""
    h, w = frame.shape[:2]
    scale = min(960 / w, 540 / h)
    size = np.array([round(w * scale), round(h * scale)])
    offset = ([960, 540] - size) // 2
    canvas = np.zeros((540, 960, 3), np.uint8)
    x, y = offset
    canvas[y : y + size[1], x : x + size[0]] = cv.resize(
        frame, tuple(size), interpolation=cv.INTER_AREA
    )

    def point(p):
        return tuple(map(int, np.rint(p * size + offset)))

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

    return canvas, point, label


def overlay(frame, row, tracks, view=None):
    h, w = frame.shape[:2]
    canvas, point, label = prepare(frame)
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
def encoder(path):
    """Encode raw 960 x 540 frames at ten per second."""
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
    count = 0
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as process:

        def write(canvas):
            nonlocal count
            count += 1
            process.stdin.write(canvas.tobytes())

        yield write
    if process.returncode or not count or scan(path)["frames"] != count:
        raise ValueError("Incomplete lane preview")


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
    with (
        (out / "lanes.jsonl").open("x") as log,
        encoder(path) as write,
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
            write(overlay(frame, row, tracks, view))

        yield observe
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


def render_model(src, out, digest, cache=None):
    """Replay a recording through the driving model at 20 Hz and report at 10 Hz."""
    from . import road_lanes, road_model

    model = road_model.RoadModel()
    out.mkdir(parents=True, exist_ok=False)
    rows = None
    if cache:
        rows = [json.loads(line) for line in cache.read_text().splitlines()]
    aim = road_model.calibrate(src, model)
    counts = Counter(
        samples=0, own_lane=0, side_lane=0, line=0, color=0, pattern=0, assigned=0
    )
    if aim:
        model.reset()
        count = due = 0
        lanes = None
        with (
            (out / "lanes.jsonl").open("x") as log,
            encoder(out / "preview.mp4") as write,
        ):
            for t, frame, _ in frames(src, road_model.HZ):
                h, w = frame.shape[:2]
                if lanes is None:
                    lanes = road_lanes.RoadLanes(road_model.Camera(*aim, w, h))
                estimate = model.update(t, frame, lanes.camera)
                # Every sample of the 10 Hz decoder also appears at 20 Hz.
                if t + 1e-7 < due:
                    continue
                due = (int((t + 1e-7) * 10) + 1) / 10
                boxes = []
                if rows is not None:
                    if count == len(rows):
                        raise ValueError("Missing track sample")
                    stamp, boxes = rows[count]
                    if stamp != t:
                        raise ValueError("Track timestamps do not match")
                count += 1
                row = lanes.update(t, frame, estimate, boxes, road_model.AHEAD)
                names = {lane["id"] for lane in row["lanes"]}
                counts["samples"] += 1
                counts["own_lane"] += "own lane" in names
                counts["side_lane"] += bool(names - {"own lane"})
                counts["line"] += bool(row["lines"])
                counts["color"] += any(z["color"] for z in row["lines"])
                counts["pattern"] += any(
                    set(z["stripes"]) - {"unknown"} for z in row["lines"]
                )
                counts["assigned"] += any(row["vehicle_lanes"].values())
                print(json.dumps(row, allow_nan=False), file=log)
                canvas, point, label = prepare(frame)
                road_lanes.overlay(canvas, point, label, row, boxes, (w, h), aim[1])
                label(
                    f"{t:.3f} s    S solid    D dashed    ? unclear    Blue = own lane",
                    (12, 24),
                )
                write(canvas)
        if rows is not None and count != len(rows):
            raise ValueError("Extra track samples")
    save(
        out / "coverage.json",
        {
            "source_sha256": digest,
            "source": "model",
            "model_sha256": road_model.SHA256,
            "tracked": rows is not None,
            "vanishing_point": aim,
            "frames": counts,
        },
    )
    if not aim:
        text = """**Lane detection was off.** The recording has too little steady straight driving to aim the camera.
At least two seconds above roughly 4 m/s are needed, and repeated estimates must agree."""
    else:
        text = f"""[Video](preview.mp4) · [Source times and geometry](lanes.jsonl) · [Coverage](coverage.json)

The video plays at 10 samples per second. Use the displayed source time for review.
The camera's direction of travel appears at {aim[0]:.1%} of image width and {aim[1]:.1%} of image height. The gray line shows that height.

Of {counts["samples"]} sampled frames, {counts["line"]} had a line above 50% model confidence and {counts["own_lane"]} had both sides of the camera car's lane.
{counts["side_lane"]} had a neighboring lane and {counts["assigned"]} had a vehicle in a lane.
Paint color was settled for at least one line in {counts["color"]} frames and its pattern in {counts["pattern"]}.

The openpilot driving model estimates line positions, including through gaps and behind vehicles. It does not see color or pattern.
Those come from paint measured beside each line over the last second. S means apparently solid, D means dashed and ? means unclear."""
    (out / "report.md").write_text(f"""# Experimental lane preview (driving model)

{text}

Model confidence is not measured accuracy. These estimates cannot establish lane use, travel direction or a violation.
""")


def render(src, out, digest, cache=None, source="paint"):
    """Replay a recording against finished tracks, which supply the horizon."""
    if source == "model":
        return render_model(src, out, digest, cache)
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


def run(src, out, analysis=None, source="paint"):
    src = src.expanduser().resolve()
    if not src.is_file():
        raise ValueError("Choose one local video file")
    digest = checksum(src)
    if analysis:
        summary = json.loads((analysis / "summary.json").read_text())
        if summary["source_sha256"] != digest:
            raise ValueError("Analysis belongs to a different recording")
    out = out.expanduser()
    render(src, out, digest, analysis / "tracks.jsonl" if analysis else None, source)
    print(out / "report.md")
