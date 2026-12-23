"""Offline, image-space review for pedestrian visibility gaps at zebra crossings."""

import argparse
import json
import subprocess
from pathlib import Path

import cv2 as cv
import numpy as np
import yaml

from . import distant
from .media import frames, save, scan
from .model import Detector, checksum
from .paint import PaintTracker, axis, draw_paint
from .stripe_gap import screen
from .wheel import runs


def mid(box):
    return (box[0] + box[2]) / 2


def crossing(frame, person, *, profile=False):
    """Find four regular bright bars near foot level, on multiple scan rows."""
    h = person[3] - person[1]
    y0 = max(0, int(person[3] - 0.12 * h))
    road = frame[y0 : int(person[3] + 0.38 * h)]
    if not road.size:
        return ([], []) if profile else []
    gray = cv.cvtColor(road, cv.COLOR_BGR2GRAY)
    gray = cv.morphologyEx(
        gray, cv.MORPH_CLOSE, np.ones((1, max(3, int(0.1 * h))), np.uint8)
    )
    band = []
    found = []
    for i in range(0, len(gray), 2):
        row = gray[i]
        bars = [
            (a, b)
            for a, b in runs(row > max(150, np.median(row) + 38))
            if 0.14 * h < b - a < 0.55 * h
        ]
        for j in range(len(bars) - 3):
            group = bars[j : j + 4]
            widths = [b - a for a, b in group]
            step = np.diff([(a + b) / 2 for a, b in group])
            if max(widths) > 1.45 * min(widths) or max(step) > 1.2 * min(step):
                continue
            if not 1.7 < np.mean(step) / np.mean(widths) < 4:
                continue
            if group[0][0] - 3.6 * h <= mid(person) <= group[-1][1] + 3.6 * h:
                band.append(y0 + i)
            if not group[0][0] - 1.5 * h <= mid(person) <= group[-1][1] + 1.5 * h:
                continue
            found.append([[a, b, y0 + i] for a, b in group])
            break
    bars = found[len(found) // 2] if len(found) >= 3 else []
    if not profile:
        return bars
    return bars, [min(band), max(band)] if bars else []


def detect(src, on_tracks=None, detail=None):
    model = Detector(yaml.safe_load(Path("configs/baseline.yaml").read_text()))
    model.reset()
    tracker = PaintTracker()
    rows = []
    for t, frame, _ in frames(src, 10):
        boxes = (
            model.net.predict(
                frame,
                device="cpu",
                imgsz=960,
                rect=True,
                conf=0.1,
                classes=[0, 1, 2, 3, 5, 7],
                verbose=False,
                save=False,
            )[0]
            .boxes.cpu()
            .numpy()
        )
        objects = {}
        tracked = model.track(boxes).tolist()
        if on_tracks is not None:
            on_tracks(t, frame, tracked)
        for row in tracked:
            a, b, x, y, k, s, c, _ = row
            if s < 0.25 or c not in (0, 2, 5, 7):
                continue
            box = list(map(int, [a, b, x, y]))
            bars, band = (
                crossing(frame, box, profile=True)
                if c == 0 and y - b >= 40
                else ([], [])
            )
            objects[int(k)] = {
                "box": box,
                "kind": int(c),
                "bars": bars,
                "band": band,
            }
        tracker.update(t, frame, objects)
        if detail is not None:
            detail.append((t, *distant.observe(model, frame, objects)))
        rows.append((t, objects))
    return rows


def candidates(rows):
    events = []
    for i in range(2, len(rows) - 3):
        t, objects = rows[i]
        for pid, p in objects.items():
            if (
                p["kind"]
                or pid in rows[i + 1][1]
                or not all(pid in rows[k][1] for k in (i - 1, i - 2))
            ):
                continue
            a = p["box"]
            h = a[3] - a[1]
            if h < 40:
                continue
            for j in range(i + 4, min(i + 17, len(rows) - 2)):
                u, after = rows[j]
                if u - t > 1.6:
                    break
                for qid, q in after.items():
                    if (
                        q["kind"]
                        or qid in rows[j - 1][1]
                        or not all(qid in rows[k][1] for k in (j + 1, j + 2))
                    ):
                        continue
                    b = q["box"]
                    if (
                        abs(mid(a) - mid(b)) > 0.8 * h
                        or abs(a[3] - b[3]) > 0.4 * h
                        or not 0.65 * h < b[3] - b[1] < 1.45 * h
                    ):
                        continue
                    if not any(
                        qid in obj
                        and (
                            obj[qid]["bars"]
                            or obj[qid].get("paint", {}).get("source") == "adaptive"
                        )
                        for _, obj in rows[j : j + 5]
                    ):
                        continue
                    for vid, v in objects.items():
                        if v["kind"] == 0 or vid not in after:
                            continue
                        start, end = v["box"], after[vid]["box"]
                        if (mid(start) - mid(a)) * (mid(end) - mid(b)) >= 0:
                            continue
                        if abs(mid(start) - mid(end)) < h:
                            continue
                        cover = []
                        for seconds, obs in rows[i + 1 : j]:
                            if vid not in obs:
                                continue
                            l, top, r, bottom = obs[vid]["box"]
                            x = mid(a) + (mid(b) - mid(a)) * (seconds - t) / (u - t)
                            if (
                                l <= x <= r
                                and top < a[3] - 0.4 * h
                                and bottom >= a[3] - 0.1 * h
                            ):
                                cover.append(seconds)
                        if len(cover) < 3 or len(cover) < 0.5 * (j - i - 1):
                            continue
                        events.append(
                            {
                                "before_s": t,
                                "after_s": u,
                                "vehicle": vid,
                                "person_before": pid,
                                "person_after": qid,
                                "overlap_samples_s": cover,
                            }
                        )
    return events


def render(src, out, rows, event):
    start, end = event["before_s"], event["after_s"]
    gap = bool(event["overlap_samples_s"])
    measurements = {m["time_s"]: m for m in event.get("measurements", [])}
    stills = {start, end}
    if gap:
        stills.add(event["overlap_samples_s"][len(event["overlap_samples_s"]) // 2])
    if "tracked_min" in event:
        stills.add(event["tracked_min"]["time_s"])
    if measurements:
        stills.add(event["best"]["time_s"])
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
        "1440x840",
        "-r",
        "5",
        "-i",
        "pipe:0",
        "-an",
        "-c:v",
        "libx264",
        "-crf",
        "16",
        "-pix_fmt",
        "yuv420p",
        str(out),
    ]
    if "crop_people" in event:
        people = {float(t): box for t, box in event["crop_people"].items()}
        cars = {float(t): box for t, box in event["crop_vehicle"].items()}
        anchor = people[end]
    else:
        anchor = next(o[event["person_after"]]["box"] for sec, o in rows if sec == end)
    count = 0
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        for (t, obs), (actual, frame, _) in zip(rows, frames(src, 10), strict=True):
            if actual != t:
                raise ValueError("Timestamp mismatch")
            if not min([start, *measurements]) - 1.1 <= t <= end + 2:
                continue
            panel = np.full((840, 1440, 3), (29, 22, 17), np.uint8)
            h, w = frame.shape[:2]
            if "crop_people" in event:
                p = {"box": people[t]} if t in people else None
                v = {"box": cars[t]} if t in cars else None
            else:
                p = (
                    obs.get(
                        event["person_before"] if t <= start else event["person_after"]
                    )
                    if not gap or not start < t < end
                    else None
                )
                v = obs.get(event["vehicle"])
            size = min(w // 3, h)
            x0 = int(
                np.clip(
                    mid(p["box"] if p and t > end else anchor) - size * 0.46,
                    0,
                    w - size,
                )
            )
            y0 = int(np.clip(anchor[3] - size * 0.27, 0, h - size // 2))
            panel[60:420] = cv.resize(
                frame[int(h * 0.45) : int(h * 0.895)], (1440, 360)
            )
            crop = frame[y0 : y0 + size // 2, x0 : x0 + size].copy()
            for obj, color, label in [
                (v, (0, 175, 255), "Vehicle"),
                (p, (90, 255, 90), "Person"),
            ]:
                if not obj:
                    continue
                a, b, x, y = obj["box"]
                cv.rectangle(crop, (a - x0, b - y0), (x - x0, y - y0), color, 3)
                cv.putText(
                    crop,
                    label,
                    (max(0, a - x0), max(20, b - y0 - 9)),
                    cv.FONT_HERSHEY_DUPLEX,
                    0.65,
                    color,
                    2,
                    cv.LINE_AA,
                )
                draw_paint(
                    crop,
                    obj,
                    lambda xx, yy, x0=x0, y0=y0: (round(xx) - x0, round(yy) - y0),
                )
            m = measurements.get(t)
            if m:
                along, normal = axis(m.get("angle", 0))
                origin = np.array([mid(p["box"]) - x0, p["box"][3] - y0]) + normal * 30
                delta = m["direction"] * m["pitch_px"] * along
                for step in range(4):
                    tick = origin + step * delta
                    cv.line(
                        crop,
                        tuple(np.rint(tick - 8 * normal).astype(int)),
                        tuple(np.rint(tick + 8 * normal).astype(int)),
                        (45, 45, 255),
                        3,
                    )
                cv.line(
                    crop,
                    tuple(origin.astype(int)),
                    tuple((origin + 3 * delta).astype(int)),
                    (45, 45, 255),
                    3,
                )
            if "crop_people" in event and p:
                x = round(mid(p["box"]) - x0)
                y = max(12, p["box"][1] - y0 - 38)
                cv.arrowedLine(
                    crop,
                    (x, y),
                    (x + event["direction"] * 55, y),
                    (90, 255, 90),
                    3,
                    tipLength=0.3,
                )
            panel[438:838, 320:1120] = cv.resize(crop, (800, 400))
            title = (
                "Visibility gap"
                if gap and start < t < end
                else "Visible pedestrian"
                if p
                else "Context"
            )
            if "crop_people" in event and p:
                travel = "left to right" if event["direction"] > 0 else "right to left"
                title = f"Image motion: {travel}"
                if t > end and event["separating"]:
                    title += " / vehicle behind"
            if m:
                title = f"{m.get('paint_source', 'direct').title()} est. {m['intervals']:.2f} stripe intervals   /   Red = 3 intervals"
            cv.putText(
                panel,
                f"{t:.2f} s    /    {title}    /    Half speed",
                (28, 41),
                cv.FONT_HERSHEY_DUPLEX,
                1,
                (255, 255, 255),
                2,
                cv.LINE_AA,
            )
            proc.stdin.write(panel.tobytes())
            count += 1
            if t in stills and not cv.imwrite(
                str(out.with_name(f"{out.stem}-{t:.2f}.png")), panel
            ):
                raise OSError("Still export failed")
    if proc.returncode or scan(out)["frames"] != count:
        raise ValueError("Video export failed")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    run(parser.parse_args())


def run(args, on_tracks=None):
    src = args.input.resolve()
    if not src.is_file():
        raise ValueError("Select a local file")
    args.out.mkdir(parents=True, exist_ok=False)
    detail = []
    rows = detect(src, on_tracks, detail)
    events = screen(rows, candidates(rows))
    events.extend(distant.gaps(detail))
    save(
        args.out / "review.json",
        {
            "source_sha256": checksum(src),
            "samples": len(rows),
            "candidates": events,
            "detections": rows,
        },
    )
    report = [
        "# 未禮讓行人 · Pedestrian review",
        "",
        f"{sum(not e.get('separating') for e in events)} review event(s) and {sum(bool(e.get('separating')) for e in events)} observation(s) in {len(rows)} samples at 10 Hz.",
        "",
        "Green marks a detected person, orange the vehicle and cyan a possible zebra crossing. Dashed pink marks tracked paint. Red spans three local stripe intervals. A visibility gap has no measured distance. Matching across a gap is estimated. Image overlap cannot establish physical distance, identity or failure to yield.",
        "",
    ]
    for name in ("direct", "adaptive", "tracked"):
        count = sum(
            any(
                v["bars"]
                if name == "direct"
                else v.get("paint", {}).get("source") == name
                for v in obs.values()
            )
            for _, obs in rows
        )
        report.append(f"- {name.capitalize()} paint samples — {count}")
    if not events:
        report.extend(
            [
                "",
                "No qualifying measurement. Check the original footage for obscured markings or an unsupported camera view.",
            ]
        )
    for i, event in enumerate(events, 1):
        render(src, args.out / f"review-{i}.mp4", rows, event)
        if "crop_people" in event:
            report.append("- Central crop · " + distant.describe(event))
        if "best" in event:
            m = event["best"]
            report.append(
                f"- [Selected frame at {m['time_s']:.2f} s](review-{i}-{m['time_s']:.2f}.png) · {m['intervals']:.2f} estimated stripe intervals · {m['priority']} priority · {m.get('paint_source', 'direct')} paint · direction from {m['direction_source']}."
            )
        if "tracked_min" in event and event["best"] != event["tracked_min"]:
            m = event["tracked_min"]
            report.append(
                f"- [Supplementary tracked estimate at {m['time_s']:.2f} s](review-{i}-{m['time_s']:.2f}.png) · {m['intervals']:.2f} stripe intervals using partly hidden paint."
            )
        report.append(
            f"- [{event['before_s']:.2f}–{event['after_s']:.2f} s](review-{i}.mp4) · {len(event['overlap_samples_s'])} vehicle overlaps with the estimated pedestrian position."
        )
    (args.out / "report.md").write_text("\n".join(report) + "\n")
    print(json.dumps(events))


if __name__ == "__main__":
    main()
