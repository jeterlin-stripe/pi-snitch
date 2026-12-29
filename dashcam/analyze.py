"""Single-recording offline analysis and evidence timeline."""

import json
import shutil
from argparse import Namespace
from collections import Counter, defaultdict
from pathlib import Path

import cv2 as cv
import numpy as np
import yaml

from . import (
    lane_preview,
    oblique,
    pedestrian,
    summary,
    triage,
    waiting,
    wheel_review,
)
from .amber import amber_activity, patch
from .lane_pass import crossings, stripes
from .media import inspect, save
from .model import checksum
from .plate import consensus, read_rear
from .replay import replay
from .right_turn import assess, left_divider, position, relative_motion, right_mark
from .screen import background


class Cars:
    """Collect compatible measurements without rerunning the pedestrian tracker."""

    def __init__(self, ocr):
        self.ocr = ocr
        self.pairs = oblique.PairReview()
        self.boxes = defaultdict(dict)
        self.paint = defaultdict(list)
        self.turns = defaultdict(list)
        self.amber = defaultdict(list)
        self.readings = defaultdict(list)
        self.motion = []
        self.size = None
        self.distant = None
        self.previous = None

    def observe(self, t, frame, tracks):
        self.pairs.observe(t, frame, tracks)
        h, w = frame.shape[:2]
        self.size = (w, h)
        gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
        small = cv.resize(gray, (960, 540))
        distant = cv.resize(gray, (480, 270))[:130]
        if self.distant is not None:
            last, before = self.distant
            boxes = [(0, 0, *(np.array(z[:4]) / [w, h, w, h])) for z in tracks]
            moved = background(before, distant, boxes)
            if moved is not None and t > last:
                self.motion.append((t, moved / (t - last)))
        self.distant = (t, distant)
        current = {}
        for z in tracks:
            if z[6] != 2:
                continue
            k = int(z[4])
            box = list(map(round, np.clip(z[:4], 0, [w, h, w, h])))
            l, b, r, y = box
            if min(r - l, y - b) < 8:
                continue
            self.boxes[k][t] = box
            car = frame[b:y, l:r]
            if r - l >= 45:
                self.paint[k].append((t, stripes(gray, box)))
            if min(r - l, y - b) >= 45:
                self.amber[k].append((t, patch(car)))
            if self.ocr and r - l >= 165:
                self.readings[k].extend((t, s) for s in read_rear(car) if s)
            if min(r - l, y - b) < 30:
                continue
            scaled = np.array(box) * np.array([960 / w, 540 / h] * 2)
            current[k] = scaled
            flow = None
            if self.previous:
                last, prev, before = self.previous
                if 0 < t - last <= 0.16 and k in before:
                    flow = relative_motion(prev, small, before[k], scaled)
            mark = right_mark(frame, box)
            edge = left_divider(frame, box, mark) if mark else None
            row = {"t": t, "box": box, "flow": flow, "mark": mark, "edge": edge}
            row["position"] = position(row)
            self.turns[k].append(row)
        self.previous = (t, small, current)


def car_reports(src, out, cars, unified):
    from tools import lane_review, right_turn_review, signal_review

    for k, boxes in cars.boxes.items():
        dest = out / "cars" / str(k)

        def link(path):
            return path.relative_to(out).as_posix()

        def event(kind, a, b, path, detail, status="manual", track=k, **extra):
            unified["events"].append(
                {
                    "kind": kind,
                    "start": a,
                    "end": b,
                    "track": track,
                    "detector": "cars",
                    "evidence": link(path),
                    "status": status,
                    "detail": f"Car {track} · {detail}",
                    **extra,
                }
            )

        readings = cars.readings.get(k, [])
        plate, votes = consensus(readings)
        if votes:
            unified["plates"][str(k)] = {"candidate": plate, "votes": votes}
        if readings:
            save(
                dest / "ocr.json",
                {"readings": readings, "candidate": plate, "votes": votes},
            )
        for i, part in enumerate(crossings(cars.paint[k]), 1):
            dest.mkdir(parents=True, exist_ok=True)
            lane_review.review(src, dest, i, part, boxes)
            data = json.loads((dest / f"crossing-{i}.json").read_text())
            signal = data["signal"]
            detail = f"{signal['direction']} indicator before: {signal['before']['status']}, during: {signal['during']['status']}"
            if data["wide_amber_pulses"]:
                detail += ". Wider amber activity needs side verification."
            event(
                "Lane crossing and signal check",
                part[0][0],
                part[-1][0],
                dest / f"crossing-{i}.mp4",
                detail,
            )
        if amber_activity(cars.amber[k]):
            run = dest / "signal"
            signal_review.run(
                Namespace(video=src, tracks=out / "tracks.jsonl", track=k, out=run),
                ocr=cars.ocr,
            )
            data = json.loads((run / "measurements.json").read_text())
            pulses = data["pulses"]
            if data["plate_matches"]:
                entry = unified["plates"].setdefault(
                    str(k), {"candidate": None, "votes": {}}
                )
                entry["angled_votes"] = dict(
                    Counter(m[0] for m in data["plate_matches"])
                )
            unified["reports"].append(link(run / "report.md"))
            if pulses:
                event(
                    "Amber flashes",
                    pulses[0][0],
                    pulses[-1][1],
                    run / "signal.mp4",
                    f"{len(pulses)} pulses · {data['side'] or 'side unresolved'}",
                    "observation",
                )
        turns = cars.turns[k]
        result = assess(turns)
        if "motion" in result:
            run = dest / "turn"
            right_turn_review.render(src, k, run, turns)
            unified["reports"].append(link(run / "report.md"))
            a = result["motion"][0]
            event(
                "Right turn review",
                result.get("paired", [a])[0],
                result["motion_runs"][-1][1],
                run / "review.mp4",
                result["status"],
                "candidate" if result["candidate"] else "manual",
                marked="marking" in result,
            )


def analyze_recording(src, out, *, ocr=True, masks=False, lanes=None):
    src = src.expanduser().resolve()
    out = out.expanduser().absolute()
    if not src.is_file():
        raise ValueError("Choose one local video file")
    if out.exists() or out.is_symlink():
        raise FileExistsError("Choose a new output directory")
    if lanes == "model":
        from .road_model import RoadModel

        RoadModel()  # Report a missing or changed model before the long passes.
    requested = ocr
    ocr = ocr and bool(shutil.which("tesseract"))
    out.mkdir(parents=True, exist_ok=False)
    config = Path("configs/baseline.yaml")
    cfg = yaml.safe_load(config.read_text())
    cfg["event"]["lane_changes"] = True
    effective = out / "config.yaml"
    effective.write_text(yaml.safe_dump(cfg, sort_keys=False))
    manifest = out / "manifest.json"
    print("Inspecting local recording", flush=True)
    inspect(src, manifest)
    digest = checksum(src)
    runs = {name: out / name for name in ("lines", "wheel", "straddle", "pedestrian")}
    coverage = [
        "Centerline and lane replay · lane changes enabled for this run only.",
        "Angled double yellow and white crossings · 10 Hz box estimates. Interrupted paint requires manual review.",
        "Double white contact and straddling · native frames.",
        "Pedestrian clearance and car tracking · 10 Hz. Car IDs refer to tracks.jsonl only.",
        "Car crossings and right turns · image estimates. Repeated amber at 10 Hz triggers native-frame review. Missing flashes do not prove an unused signal.",
        "OCR · "
        + (
            "local Tesseract"
            if ocr
            else "skipped (Tesseract unavailable)"
            if requested
            else "disabled"
        ),
        "Crosswalk segmentation · "
        + ("local masks" if masks else "disabled (use --masks)"),
    ]
    # Someone waiting while others drive over the crosswalk needs the crosswalk model.
    crosswalks = waiting.installed()
    coverage.append(
        "Vehicles passing a person at a crosswalk · "
        + (
            "only while the camera car stands still. Traffic lights are not checked."
            if crosswalks
            else "skipped (crosswalk model not installed)"
        )
    )
    unified = {
        "source_sha256": digest,
        "events": [],
        "reports": [],
        "plates": {},
        "coverage": coverage,
    }
    print("Checking centerlines and lane changes", flush=True)
    replay(
        Namespace(
            config=effective,
            manifest=manifest,
            out=runs["lines"],
            split="dev",
            seconds=None,
            overlay=None,
        )
    )
    print("Tracking vehicles and pedestrians", flush=True)
    cars = Cars(ocr)
    with (out / "tracks.jsonl").open("x") as cache:

        def observe(t, frame, tracks):
            print(json.dumps([t, tracks]), file=cache)
            cars.observe(t, frame, tracks)

        pedestrian.run(Namespace(input=src, out=runs["pedestrian"]), observe)
    if lanes:
        print("Previewing lanes", flush=True)
        lane_preview.render(
            src, out / "lanes", digest, out / "tracks.jsonl", source=lanes
        )
        coverage.append("Experimental lane fits · 10 Hz preview only.")
        unified["reports"].append("lanes/report.md")
    print("Reviewing signals and turns", flush=True)
    car_reports(src, out, cars, unified)
    oblique.report(src, out, cars.pairs, unified["events"])
    unified["motion"], unified["paint"] = cars.motion, cars.paint
    if crosswalks:
        from .segment import Mapillary

        print("Checking crosswalks during stops", flush=True)
        with (out / "tracks.jsonl").open() as f:
            tracks = [json.loads(line) for line in f]
        waiting.report(
            src, out, tracks, cars.motion, Mapillary, cars.size, unified["events"]
        )
    print("Checking both double white rules", flush=True)
    wheel_review.analyze(
        Namespace(input=src, out=runs["wheel"], config=effective),
        pair_out=runs["straddle"],
    )
    if masks:
        from .crosswalk import review
        from .segment import Mapillary

        runs["regions"] = out / "regions"
        review(src, runs["pedestrian"], runs["regions"], Mapillary())
    items = summary.build(src, out, unified=unified, **runs)
    kept = sum("aside" not in z for z in items)
    lane = sum(z.get("aside") == triage.LANE for z in items)
    print(
        f"{kept} entries to review, {lane} about lane changes, "
        f"{len(items) - kept - lane} set aside · {out / 'report.md'}"
    )
    return items
