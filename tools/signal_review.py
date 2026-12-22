"""Check amber activity across a selected rear car track, even without a lane crossing."""

import argparse
import json
import subprocess
from fractions import Fraction
from pathlib import Path

import cv2 as cv
import numpy as np

from dashcam.amber import amber_runs, patch
from dashcam.media import frames, save
from dashcam.plate import normalize
from tools.car_review import label
from tools.lane_review import interpolate


def plates(car):
    h, w = car.shape[:2]
    gray = cv.cvtColor(car, cv.COLOR_BGR2GRAY)
    mask = cv.inRange(cv.cvtColor(car, cv.COLOR_BGR2HSV), (0, 0, 150), (179, 75, 255))
    for cnt in cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)[0]:
        a, d, u, k = cv.boundingRect(cnt)
        if k >= 24 and 0.1 * w < u < 0.42 * w and 1.55 < u / k < 3.3 and d > 0.51 * h:
            crop = cv.resize(gray[d : d + k, a : a + u], (400, 165))
            raw = (
                subprocess.run(
                    [
                        "tesseract",
                        "stdin",
                        "stdout",
                        "--psm",
                        "7",
                        "-c",
                        "tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-",
                    ],
                    input=cv.imencode(".png", crop)[1].tobytes(),
                    capture_output=True,
                    check=True,
                )
                .stdout.decode()
                .strip()
            )
            if normalize(raw):
                yield normalize(raw), (a + u / 2) / w, [a, d, u, k]


def plate_side(spots, anchors):
    """Use same-frame geometry even when the plate characters are ambiguous."""
    pulses = amber_runs(spots)
    matches = []
    for t, spot in spots:
        if not spot or t not in anchors or not any(a <= t <= b for a, b, *_ in pulses):
            continue
        plate, x, _ = anchors[t]
        if abs(spot[0] - x) > 0.12:
            matches.append((plate, "right" if spot[0] > x else "left", t))
    sides = {row[1] for row in matches}
    return matches, matches[0][1] if len(matches) >= 2 and len(sides) == 1 else None


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("video", type=Path)
    p.add_argument("tracks", type=Path)
    p.add_argument("track", type=int)
    p.add_argument("out", type=Path)
    run(p.parse_args())


def run(args, *, ocr=True):
    out = args.out
    out.mkdir(exist_ok=True, parents=True)
    rows = list(map(json.loads, args.tracks.read_text().splitlines()))
    boxes = {
        t: z[:4] for t, obs in rows for z in obs if z[4] == args.track and z[6] == 2
    }
    if not boxes:
        raise ValueError("Car track absent")
    times = sorted(boxes)
    values = np.array([boxes[t] for t in times])
    spots = []
    anchors = {}
    data = {}
    next_read = times[0]
    for t, im, _ in frames(args.video):
        pos = interpolate(times, values, t, 0.151)
        if pos is None:
            continue
        l, b, r, y = map(round, np.clip(pos, 0, [im.shape[1], im.shape[0]] * 2))
        if min(r - l, y - b) < 45:
            continue
        car = im[b:y, l:r]
        spot = patch(car)
        spots.append((t, spot))
        data[t] = ((l, b, r, y), spot)
        if ocr and t + 1e-6 >= next_read:
            next_read = t + 0.1
            for plate, x, rect in plates(car):
                anchors[t] = (plate, x, rect)
    pulses = amber_runs(spots)
    if not spots:
        raise ValueError("No usable views")
    matches, side = plate_side(spots, anchors)
    identification = (
        f"Likely {side} indicator assuming a centered rear plate"
        if side
        else "Side unresolved"
    )
    from collections import Counter

    votes = Counter(m[0] for m in matches)
    identification += "\n\nPlate readings during pulses (OCR can disagree) — " + (
        ", ".join(f"{plate} × {n}" for plate, n in votes.most_common()) or "none"
    )
    fps = Fraction(
        subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=avg_frame_rate",
                "-of",
                "csv=p=0",
                str(args.video),
            ],
            text=True,
        ).strip()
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
        str(fps),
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
        str(out / "signal.mp4"),
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as pipe:
        for t, im, _ in frames(args.video):
            if t < times[0] - 0.4 or t > times[-1] + 0.4:
                continue
            view = cv.resize(im, (1280, 720), interpolation=cv.INTER_AREA)
            sx, sy = 1280 / im.shape[1], 720 / im.shape[0]
            active = next(
                (i for i, z in enumerate(pulses, 1) if z[0] <= t <= z[1]), None
            )
            if t in data:
                (l, b, r, y), spot = data[t]
                cv.rectangle(
                    view,
                    (round(sx * l), round(sy * b)),
                    (round(sx * r) - 1, round(sy * y) - 1),
                    (80, 235, 100),
                    2,
                )
                if active and spot:
                    x, y0, _ = spot
                    cv.ellipse(
                        view,
                        (round(sx * (l + x * (r - l))), round(sy * (b + y0 * (y - b)))),
                        (
                            max(26, round(0.16 * sx * (r - l))),
                            max(14, round(0.13 * sy * (y - b))),
                        ),
                        0,
                        0,
                        360,
                        (0, 200, 255),
                        4,
                    )
                if t in anchors:
                    plate, _, (a, d, u, k) = anchors[t]
                    cv.rectangle(
                        view,
                        (round((l + a) * sx), round((b + d) * sy)),
                        (round((l + a + u) * sx), round((b + d + k) * sy)),
                        (255, 230, 20),
                        2,
                    )
                    label(view, plate, round((l + a) * sx), round((b + d) * sy) - 9)
            view[:92] = (25, 25, 25)
            label(
                view,
                f"{t:.2f} s    |    Car {args.track}    |    "
                + (
                    f"Amber pulse {active} / {len(pulses)}"
                    if active
                    else "No accepted pulse in this frame"
                ),
                26,
                39,
            )

            def timeline(s):
                return round(
                    30 + 1220 * (s - times[0] + 0.4) / (times[-1] - times[0] + 0.8)
                )

            cv.line(view, (30, 70), (1250, 70), (90, 90, 90), 7)
            for start, end, *_ in pulses:
                cv.line(
                    view, (timeline(start), 70), (timeline(end), 70), (0, 190, 255), 10
                )
            cv.line(view, (timeline(t), 55), (timeline(t), 85), (255, 255, 255), 3)
            if active and t in anchors:
                cv.imwrite(str(out / f"pulse-{t:.2f}.jpg"), view)
            pipe.stdin.write(view.tobytes())
    if pipe.returncode:
        raise RuntimeError("Encoding failed")
    save(
        out / "measurements.json",
        {"pulses": pulses, "plate_matches": matches, "side": side, "spots": spots},
    )
    summary = [
        f"# {identification}",
        f"{len(pulses)} repeated amber pulses on track {args.track}. [Marked video](signal.mp4) · [Data](measurements.json)",
        "The amber ellipse follows the strongest flashing patch. Green marks the vehicle. Cyan marks a plate reading. This review cannot rule out simultaneous hazards or establish when a turn began.",
        "|Start (s)|End (s)|Center (s)|",
        "|---|---|---|",
    ]
    summary.extend(f"|{a:.2f}|{b:.2f}|{c:.2f}|" for a, b, c, *_ in pulses)
    report = "\n\n".join(summary[:3]) + "\n\n" + "\n".join(summary[3:]) + "\n"
    (out / "report.md").write_text(report)
    print(report, matches)


if __name__ == "__main__":
    main()
