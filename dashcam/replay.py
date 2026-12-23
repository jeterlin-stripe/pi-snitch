import json
import resource
import shutil
import subprocess
import sys
from collections import Counter, defaultdict, deque
from pathlib import Path
from time import perf_counter as now

import cv2 as cv
import numpy as np
import yaml

from .centerline import (
    Centerline,
    PartialCrossing,
    RoadFlow,
    compatible_pair,
    flag_layout,
)
from .media import export, frames, groups, save, windows
from .model import Detector, checksum
from .vision import Maneuver, Road
from .wrong_side import WrongSide
from .yellow import DoubleYellow, draw_pair, draw_projection

CLASSES = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}


def replay(args, model=None):
    cfg = yaml.safe_load(args.config.read_text())
    records = json.loads(args.manifest.read_text())
    drives = groups(records, args.split)
    if cfg["version"] != 1 or cfg["hz"] <= 0:
        raise ValueError("Unsupported configuration")
    model = model or Detector(cfg)
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(args.config, out / "config.yaml")
    save(out / "manifest.json", records)
    save(
        out / "model.json",
        {"sha256": cfg["sha256"], "config_sha256": checksum(args.config)},
    )
    (out / "versions.txt").write_bytes(
        subprocess.check_output([sys.executable, "-m", "pip", "freeze"])
    )
    yellow_cfg = dict(cfg.get("double_yellow", {}))
    enabled = yellow_cfg.pop("enabled", False)
    yellow_log = out / "double-yellow.jsonl"
    yellow_log.touch()
    counts_yellow = 0
    rule_cfg = dict(cfg.get("centerline", {}))
    review_enabled = rule_cfg.pop("enabled", False) and enabled
    reviews = []
    events = []
    queue = []
    times = defaultdict(list)
    counts = Counter()
    started = now()
    duration = original = 0
    timelines = {}
    for drive, rows in drives.items():
        end = rows[-1]["offset"] + rows[-1]["duration"]
        if args.seconds:
            end = min(end, args.seconds)
        duration += end
        original += sum(Path(r["path"]).stat().st_size for r in rows)
        gaps = [
            (r["offset"] + a, r["offset"] + b)
            for r in rows
            for a, b in r["gaps"]
            if r["offset"] + a < end
        ]
        timelines[drive] = end
        overlay = None
        due = 0
        previous = None
        epoch = 0
        drive_events = []
        drive_reviews = []
        for r in rows:
            if r["offset"] >= end:
                break
            if checksum(r["path"])[:20] != r["video_id"]:
                raise ValueError("Source changed since inspection")
            tick = now()
            for pts, frame, _ in frames(r["path"], cfg["hz"], r["offset"], end):
                t = r["offset"] + pts
                if t >= end:
                    break
                if t + 1e-7 < due:
                    continue
                counts["skipped_samples"] += max(0, int((t - due + 1e-7) * cfg["hz"]))
                due = (int((t + 1e-7) * cfg["hz"]) + 1) / cfg["hz"]
                if (
                    previous is None
                    or t - previous > cfg["event"]["gap"]
                    or any(previous <= a + 1e-6 and t >= b - 1e-6 for a, b in gaps)
                ):
                    model.reset()
                    road = Road(**cfg["road"])
                    yellow = (
                        DoubleYellow(
                            cfg["road"]["horizon"], cfg["road"]["bottom"], **yellow_cfg
                        )
                        if enabled
                        else None
                    )
                    partial_cfg = dict(cfg.get("partial_crossing", {}))
                    partial = None
                    if review_enabled and partial_cfg.pop("enabled", False):
                        short = DoubleYellow(
                            partial_cfg.pop("horizon"),
                            cfg["road"]["bottom"],
                            **dict(
                                yellow_cfg,
                                min_span=partial_cfg.pop("min_span"),
                                confirm_frames=2,
                            ),
                        )
                        partial = PartialCrossing(**partial_cfg)
                    rules = Centerline(**rule_cfg) if review_enabled else None
                    side_cfg = dict(cfg.get("wrong_side", {}))
                    side_rule = (
                        WrongSide(**side_cfg)
                        if review_enabled and side_cfg.pop("enabled", False)
                        else None
                    )
                    background = RoadFlow()
                    states = {}
                    ongoing_reviews = {}
                    history = defaultdict(lambda: deque(maxlen=5 * cfg["hz"]))
                    epoch += 1
                previous = t
                h, w = frame.shape[:2]
                times["decode"].append(now() - tick)
                tick = now()
                boxes = model.detect(frame)
                times["detect"].append(now() - tick)
                tick = now()
                tracks = model.track(boxes)
                times["track"].append(now() - tick)
                tick = now()
                pair = yellow.update(frame) if yellow else None
                short_pair = short.update(frame) if partial else None
                if pair:
                    counts_yellow += 1
                    with yellow_log.open("a") as log:
                        log.write(
                            json.dumps(
                                {
                                    "drive": drive,
                                    "video_id": r["video_id"],
                                    "time_s": t,
                                    "source_s": pts,
                                    **pair,
                                }
                            )
                            + "\n"
                        )
                times["double_yellow"].append(now() - tick)
                tick = now()
                lines, motion = road.update(frame)
                if rules:
                    vehicles = {
                        int(k): [float(a / w), float(b / h), float(c / w), float(d / h)]
                        for a, b, c, d, k, score, _, _ in tracks
                        if score >= cfg["event"]["min_score"]
                    }
                    classes = {int(row[4]): CLASSES[int(row[6])] for row in tracks}
                    flow = background.update(frame, vehicles.values()) if pair else None
                    if not pair:
                        background = RoadFlow()
                    candidates = rules.update(t, pair, vehicles, motion, flow)
                    if side_rule:
                        # Replace the short left-side motion alert with one sustained episode.
                        candidates = [
                            (k, e)
                            for k, e in candidates
                            if not (
                                e["kind"] == "wrong_way"
                                and e["reason"] == "receding on left"
                            )
                        ]
                        observed = (
                            short_pair if compatible_pair(short_pair, pair) else pair
                        )
                        candidates.extend(side_rule.update(t, observed, vehicles, flow))
                    if partial:
                        candidates.extend(
                            partial.update(
                                t,
                                short_pair,
                                vehicles,
                                compatible_pair(short_pair, pair),
                            )
                        )
                    for k, event in candidates:
                        source = next(
                            s
                            for s in reversed(rows)
                            if s["offset"] <= event["crossing_s"]
                        )
                        event.update(
                            drive=drive,
                            video_id=source["video_id"],
                            track_id=f"{epoch}-{k}",
                            uncertain=True,
                            box=vehicles[k],
                            boxes=[*history[k], [t, *vehicles[k]]],
                            source_s=event["crossing_s"] - source["offset"],
                        )
                        event["class"] = classes[k]
                        drive_reviews.append(event)
                        if event["kind"] == "wrong_side":
                            ongoing_reviews[k] = event
                    for k, event in list(ongoing_reviews.items()):
                        if event["settled_s"] < t:
                            del ongoing_reviews[k]
                        elif event["boxes"][-1][0] < t:
                            event["boxes"].append([t, *vehicles[k]])
                counts["samples"] += 1
                counts["missing_geometry"] += int(lines is None)
                debug = args.overlay and args.overlay[0] <= t < args.overlay[1]
                if debug:
                    if overlay is None:
                        overlay = cv.VideoWriter(
                            str(out / (rows[0]["video_id"] + "-debug.mp4")),
                            cv.VideoWriter_fourcc(*"mp4v"),
                            cfg["hz"],
                            (w, h),
                        )
                        if not overlay.isOpened():
                            raise ValueError("Overlay writer failed")

                    def text(value, x, y, frame=frame):
                        cv.putText(
                            frame,
                            value,
                            (int(x), int(y)),
                            cv.FONT_HERSHEY_SIMPLEX,
                            0.55,
                            (0, 255, 255),
                            2,
                        )

                    text(
                        f"{t:.3f}s"
                        + (" geometry unavailable" if lines is None else ""),
                        12,
                        24,
                    )
                    if lines is not None:
                        for line in lines:
                            cv.line(
                                frame,
                                *[
                                    (int(w * (line @ [y, 1])), int(h * y))
                                    for y in (
                                        cfg["road"]["horizon"],
                                        cfg["road"]["bottom"],
                                    )
                                ],
                                (255, 180, 0),
                                3,
                            )
                for x1, y1, x2, y2, tid, score, cls, _ in tracks:
                    tid = int(tid)
                    name = CLASSES[int(cls)]
                    box = [float(v) for v in np.array([x1, y1, x2, y2]) / [w, h, w, h]]
                    x, y = (box[0] + box[2]) / 2, box[3]
                    history[tid].append([t, *box])
                    counts[name + "_samples"] += 1
                    if score < cfg["event"]["min_score"]:
                        continue
                    if debug:
                        cv.rectangle(
                            frame,
                            (int(x1), int(y1)),
                            (int(x2), int(y2)),
                            (0, 255, 0),
                            2,
                        )
                        cv.circle(frame, (int(x * w), int(y * h)), 5, (0, 0, 255), -1)
                        text(f"{name} #{tid}", x1, y1)
                    if not cfg["event"].get("lane_changes", True):
                        continue
                    edges = lines @ [y, 1] if lines is not None else [0, 0]
                    width = edges[1] - edges[0]
                    for j, edge in enumerate(edges):
                        state = states.setdefault((tid, j), Maneuver())
                        d = (
                            float((x - edge) / width)
                            if width > 0.09 and y > cfg["road"]["horizon"]
                            else None
                        )
                        e = state.step(t, d, x, motion, **cfg["event"])
                        if debug:
                            text(
                                f"{j} {round(d, 2) if d is not None else '?'} {state.state}",
                                x1,
                                y1 + 20 * (j + 1),
                            )
                        if e:
                            source = next(
                                s
                                for s in reversed(rows)
                                if s["offset"] <= e["crossing_s"]
                            )
                            e.update(
                                video_id=source["video_id"],
                                drive=drive,
                                track_id=f"{epoch}-{tid}",
                                boundary=j,
                                boxes=list(history[tid]),
                            )
                            e["class"] = name
                            drive_events.append(e)
                            if debug:
                                text(e["reason"], 12, 50)
                    for e in reversed(drive_events):
                        if t - e["settled_s"] > 1.1:
                            break
                        if e["track_id"] == f"{epoch}-{tid}" and e["boxes"][-1][0] < t:
                            e["boxes"].append([t, *box])
                if debug:
                    if pair:
                        draw_pair(
                            frame,
                            short_pair if compatible_pair(short_pair, pair) else pair,
                        )
                    elif short_pair:
                        draw_pair(frame, short_pair)
                        text("SHORT SEGMENT - REVIEW", 12, 100)
                    active_reviews = [
                        e
                        for e in reversed(drive_reviews)
                        if t - e["settled_s"]
                        <= (0 if e["kind"] == "wrong_side" else 1.5)
                    ]
                    for j, review in enumerate(active_reviews):
                        suffix = (
                            " (projected divider)" if review.get("projected") else ""
                        )
                        if review["kind"] == "wrong_side":
                            measure = (
                                "estimated" if review["last_projected"] else "visible"
                            )
                            suffix = f" {review['duration_s']:.1f}s | divider {measure}"
                            if review["last_projected"]:
                                draw_projection(frame, observed, review["last_box"][3])
                        for a, b, c, d, k, *_ in tracks:
                            if f"{epoch}-{int(k)}" == review["track_id"]:
                                cv.rectangle(
                                    frame,
                                    (int(a), int(b)),
                                    (int(c), int(d)),
                                    (0, 130, 255),
                                    5,
                                )
                        text(
                            f"REVIEW {review['kind']} #{review['track_id']} {review['reason']}{suffix}",
                            12,
                            110 + j * 25,
                        )
                    overlay.write(frame)
                if counts["samples"] % 100 == 0:
                    states = {k: v for k, v in states.items() if t - v.last < 2}
                    history = defaultdict(
                        history.default_factory,
                        {k: v for k, v in history.items() if t - v[-1][0] < 5},
                    )
                times["geometry_events"].append(now() - tick)
                tick = now()
        if overlay:
            overlay.release()
        events.extend(drive_events)
        drive_reviews.sort(key=lambda e: e["settled_s"])
        flag_layout(drive_reviews)
        reviews.extend(drive_reviews)
        drive_events.extend(drive_reviews)
        for a, b in zip([0] + [g[1] for g in gaps], [g[0] for g in gaps] + [end]):
            selected = [e for e in drive_events if a <= e["crossing_s"] < b]
            for lo, hi, items in windows(
                selected, a, b, cfg["event"]["pre"], cfg["event"]["post"]
            ):
                clip = f"clip-{len(queue):05}.mp4"
                tick = now()
                length = export(rows, lo, hi, out / clip)
                times["export"].append(now() - tick)
                for e in items:
                    if not lo <= e["crossing_s"] < lo + length + 0.05:
                        raise ValueError("Missing crossing")
                    e["clip"] = clip
                queue.append(
                    {
                        "drive": drive,
                        "start": lo,
                        "end": hi,
                        "clip": clip,
                        "bytes": (out / clip).stat().st_size,
                    }
                )
    if enabled:
        counts["double_yellow_samples"] = counts_yellow
    elapsed = now() - started
    save(out / "queue.json", queue)
    save(out / "centerline-review.json", reviews)
    (out / "events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))
    metrics = {
        "split": args.split,
        "timelines": timelines,
        "seconds": duration,
        "wall_s": elapsed,
        "counts": dict(counts),
        "events": len(events),
        "centerline_candidates": dict(Counter(e["kind"] for e in reviews)),
        "uncertain": sum(e["uncertain"] for e in events),
        "truncated": sum(e["truncated"] for e in events),
        "fps": counts["samples"] / elapsed,
        "realtime": duration / elapsed,
        "peak_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        / (1048576 if sys.platform == "darwin" else 1024),
        "stage_ms_p50_p95": {
            k: list(np.percentile(v, [50, 95]) * 1000) for k, v in times.items()
        },
        "queued_s": sum(q["end"] - q["start"] for q in queue),
        "queued_bytes": sum(q["bytes"] for q in queue),
        "source_bytes": original if not args.seconds else None,
    }
    metrics["duration_saved"] = 1 - metrics["queued_s"] / duration
    metrics["byte_savings"] = (
        None if args.seconds else 1 - metrics["queued_bytes"] / original
    )
    save(out / "metrics.json", metrics)
    report = f"{duration:.2f}s processed, {len(events)} lane-change candidates, {metrics['fps']:.2f} analyzed FPS. Accuracy unscored."
    if not cfg["event"].get("lane_changes", True):
        report = report.replace("0 lane-change candidates, ", "")
    if enabled:
        report += f" Double yellow lines detected in {counts_yellow}/{counts['samples']} samples."
    if review_enabled:
        report += f"\n\n{len(reviews)} separate centerline review candidates. All require manual verification.\n"
        if any(e.get("layout_uncertain") for e in reviews):
            report += "\n**Check orientation.** Nearby tracks on both sides conflict with the right-hand traffic assumption. Check for mirrored footage, camera direction or a different road layout.\n"
        for e in reviews:
            report += f"\n- {e['crossing_s']:.2f}–{e['settled_s']:.2f}s [{e['kind']}]({e['clip']}) · {e['track_id']} · {e['reason']}"
            if e["kind"] == "wrong_side":
                report += f" · {e['duration_s']:.1f}s · {e['direction_evidence']} · {e['direct_samples']} direct and {e['projected_samples']} projected samples"
            if e.get("projected"):
                report += " · projected divider"
    (out / "report.md").write_text(
        report + "\n\nSee metrics.json for timings and queue sizes.\n"
    )
    print(report)
