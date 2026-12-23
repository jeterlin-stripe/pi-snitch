"""Offline review of a single file for tire proximity to paired white paint."""

import shutil
import subprocess

import cv2 as cv
import numpy as np
import yaml

from .media import frames, save, scan
from .model import Detector, checksum
from .wheel import episodes, inspect_car


def draw(frame, obs, t):
    a, b, y = obs["tread"]
    h, w = frame.shape[:2]
    size = min(h, w, max(180, round((b - a) * 9)))
    x0 = max(0, min(w - size, (a + b) // 2 - size // 2))
    y0 = max(0, min(h - size, y - size // 2))
    panel = np.full((840, 1480, 3), (30, 24, 18), np.uint8)
    crop = cv.resize(frame[y0 : y0 + size, x0 : x0 + size], (720, 720))
    marked = crop.copy()

    def point(x, y):
        return tuple(np.int32(np.array([x - x0, y - y0]) * 720 / size))

    for start, end in obs["stripes"]:
        cv.line(marked, point(*start), point(*end), (255, 248, 0), 4, cv.LINE_AA)
        slope = (end[0] - start[0]) / (end[1] - start[1])
        for yy in range(y, start[1], 4):

            def at(v, origin=start, m=slope):
                return point(origin[0] + m * (v - origin[1]), v)

            cv.line(
                marked, at(yy), at(min(yy + 2, start[1])), (0, 185, 255), 3, cv.LINE_AA
            )
    cv.line(marked, point(a, y), point(b, y), (225, 55, 245), 6, cv.LINE_AA)
    panel[80:800, 12:732] = crop
    panel[80:800, 748:1468] = marked
    for label, x, yy, color in [
        (f"{t:.3f}s   |   Original crop   |   sampled", 18, 50, (240, 240, 240)),
        (
            f"Track {obs['track']}   /   {obs['wheel']} wheel   /   {obs['stripe']} stripe",
            756,
            50,
            (240, 240, 240),
        ),
        ("Tire estimate", 18, 830, (225, 55, 245)),
        ("Measured paint", 402, 830, (255, 248, 0)),
        (f"Dashed extension across {obs['gap_px']} px gap", 756, 830, (0, 185, 255)),
    ]:
        cv.putText(
            panel, label, (x, yy), cv.FONT_HERSHEY_DUPLEX, 0.84, color, 2, cv.LINE_AA
        )
    return panel


def review(src, out, groups, *, paired=False):
    # Replay selected evidence frames with their own measured geometry.
    selected = {obs["time_s"]: obs for group in groups for obs in group}
    dest = out / ("straddle.mp4" if paired else "wheel-review.mp4")
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-n",
        "-f",
        "rawvideo",
        "-pixel_format",
        "bgr24",
        "-video_size",
        "1480x840",
        "-framerate",
        "30",
        "-i",
        "pipe:0",
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "16",
        "-pix_fmt",
        "yuv420p",
        str(dest),
    ]
    written = 0
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        for t, frame, _ in frames(src):
            if t not in selected:
                continue
            for i, group in enumerate(groups):
                for obs in group:
                    if obs["time_s"] != t:
                        continue
                    panel = (draw_pair if paired else draw)(frame, obs, t)
                    if paired and not cv.imwrite(str(out / f"sample-{i}.png"), panel):
                        raise OSError("Failed to save evidence frame")
                    repeats = 24 if obs is group[0] or obs is group[-1] else 4
                    proc.stdin.write(panel.tobytes() * repeats)
                    written += repeats
    if proc.returncode or scan(dest)["frames"] != written:
        raise ValueError("Review export failed")


def analyze(args, *, pair_out=None):
    src = args.input.expanduser().resolve()
    if not src.is_file():
        raise ValueError("Select a single local recording")
    cfg = yaml.safe_load(args.config.read_text())
    opts = cfg["wheel"]
    hits = []
    if pair_out:
        pair_out.mkdir(parents=True, exist_ok=False)
        shutil.copyfile(args.config, pair_out / "config.yaml")
    info = scan(src)
    model = Detector(cfg)
    model.reset()
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(args.config, out / "config.yaml")
    observations = []
    count = 0
    epoch = 0
    last = None
    for t, frame, _ in frames(src):
        if last is not None and t - last > opts["max_gap"] + 1e-9:
            model.reset()
            epoch += 1
        last = t
        count += 1
        boxes = model.detect(frame)
        if pair_out:
            hits.extend(pair_hits(frame, boxes, cfg, t, count - 1))
        for a, b, u, v, k, score, cls, _ in model.track(boxes):
            if int(cls) != 2 or score < cfg["event"]["min_score"]:
                continue
            for obs in inspect_car(frame, (a, b, u, v), opts):
                obs.update(
                    time_s=t,
                    track=f"{epoch + 1}-{int(k)}",
                    box=list(map(float, (a, b, u, v))),
                )
                observations.append(obs)
    if pair_out:
        write_pairs(src, pair_out, hits, count, cfg)
    groups = episodes(observations, opts)
    summary = []
    for group in groups:
        first = group[0]
        summary.append(
            {
                "track": first["track"],
                "wheel": first["wheel"],
                "stripe": first["stripe"],
                "start": first["time_s"],
                "end": group[-1]["time_s"],
                "samples": len(group),
                "gap_pixels": [
                    min(o["gap_px"] for o in group),
                    max(o["gap_px"] for o in group),
                ],
            }
        )
    save(
        out / "wheel.json",
        {
            "source": str(src),
            "sha256": checksum(src),
            "media": info,
            "frames": count,
            "candidates": summary,
            "observations": observations,
            "contact_confirmed": False,
        },
    )
    if groups:
        review(src, out, groups)
    report = [
        "# Wheel and paint review",
        "",
        f"{count} frames checked. {len(groups)} candidate intervals.",
        "",
        (
            "A dark tread estimate and two bright stripes are required. The marking class comes from the selected white-line profile. "
            "The contact patch can be hidden by the vehicle or its shadow. Physical contact is unconfirmed."
        ),
        "",
    ]
    for e in summary:
        report.append(
            f"- {e['start']:.3f}–{e['end']:.3f} s · {e['track']} · {e['wheel']} wheel area · {e['stripe']} stripe · {e['samples']} samples · {e['gap_pixels']} px gap range"
        )
    if groups:
        report += ["", "[Selected frames with pauses](wheel-review.mp4)"]
    (out / "report.md").write_text("\n".join(report) + "\n")
    print("\n".join(report))


def draw_pair(frame, obs, t):
    l, top, r, b = obs["box"]
    w = r - l
    x0 = max(0, l - w // 6)
    y0 = max(0, top - w // 12)
    crop = frame[y0 : b + w // 4, x0 : r + w // 6]
    scale = min(715 / crop.shape[1], 700 / crop.shape[0])
    clean = cv.resize(crop, None, fx=scale, fy=scale, interpolation=cv.INTER_CUBIC)
    marked = clean.copy()

    def pt(x, y):
        return round((x - x0) * scale), round((y - y0) * scale)

    level = obs["level"]
    for a, z, y in obs["wheels"]:
        cv.rectangle(
            marked, pt(a, y - w * 0.03), pt(z, level), (215, 65, 255), 3, cv.LINE_AA
        )
    for (x, y), (u, v) in obs["stripes"]:
        cv.line(marked, pt(x, y), pt(u, v), (255, 250, 20), 4, cv.LINE_AA)
        for row in range(level, y, 4):
            end = min(row + 2, y)
            cv.line(
                marked,
                pt(x + (row - y) * (u - x) / (v - y), row),
                pt(x + (end - y) * (u - x) / (v - y), end),
                (0, 185, 255),
                3,
            )
    panel = np.full((840, 1480, 3), (30, 24, 18), np.uint8)
    for img, mid in [(clean, 370), (marked, 1110)]:
        h, width = img.shape[:2]
        start = mid - width // 2
        panel[420 - h // 2 : 420 - h // 2 + h, start : start + width] = img
    for label, x, y, color in [
        (f"{t:.3f} s   /   Original crop", 25, 46, (240, 240, 240)),
        ("Double white stripes between wheels", 760, 46, (240, 240, 240)),
        ("Wheel estimates", 25, 816, (215, 65, 255)),
        ("Visible stripes", 500, 816, (255, 250, 20)),
        ("Dashed projection", 980, 816, (0, 185, 255)),
    ]:
        cv.putText(
            panel, label, (x, y), cv.FONT_HERSHEY_DUPLEX, 0.92, color, 2, cv.LINE_AA
        )
    return panel


def analyze_pair(args):

    src = args.input.expanduser().resolve()
    if not src.is_file():
        raise ValueError("Select a single local recording")
    cfg = yaml.safe_load(args.config.read_text())
    model = Detector(cfg)
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(args.config, out / "config.yaml")
    hits = []
    count = 0
    for t, frame, _ in frames(src):
        count += 1
        boxes = model.detect(frame)
        hits.extend(pair_hits(frame, boxes, cfg, t, count - 1))
    write_pairs(src, out, hits, count, cfg)


def pair_hits(frame, boxes, cfg, t, index):
    from .straddle import straddle

    for box, score, cls in zip(boxes.xyxy, boxes.conf, boxes.cls, strict=True):
        if int(cls) == 2 and score >= cfg["event"]["min_score"]:
            hit = straddle(frame, box, cfg["wheel"])
            if hit:
                hit.update(time_s=t, frame_index=index)
                yield hit


def write_pairs(src, out, hits, count, cfg):
    from .straddle import candidates

    events = candidates(hits, cfg["wheel"]["max_gap"])
    save(
        out / "straddle.json",
        {
            "source": str(src),
            "sha256": checksum(src),
            "frames": count,
            "observations": hits,
            "candidates": events,
        },
    )
    report = [
        "# Double white stripes between wheel areas",
        "",
        f"Review candidates — {len(events)}. Supporting observations — {len(hits)} in {count} frames.",
        "",
        "One frame is sufficient. Nearby matches on the same car are grouped. Wheel areas are estimated from dark edges. Dashed lines project the visible stripes through shadow. This measures position only.",
        "",
    ]
    if hits:
        review(src, out, [[hit] for hit in hits], paired=True)
        for number, event in enumerate(events, 1):
            report.extend(
                [
                    f"## Candidate {number} · {event['start_s']:.3f}–{event['end_s']:.3f} s",
                    "",
                    f"{len(event['observation_indices'])} supporting frames · [Selected frame at {event['best_time_s']:.3f} s]({event['image']})",
                    "",
                ]
            )
        report.extend(
            ["[Marked close-ups](straddle.mp4)", "", "## All observations", ""]
        )
        report.extend(
            f"- [{o['time_s']:.3f} s](sample-{i}.png) · {o['gap_px']} px projected"
            for i, o in enumerate(hits)
        )
    (out / "report.md").write_text("\n".join(report) + "\n")
    print("\n".join(report))
