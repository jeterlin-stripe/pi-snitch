"""Review crossings on a 10 Hz track and check lamps on native frames."""

import argparse
import json
import subprocess
from bisect import bisect_left
from pathlib import Path

import cv2 as cv
import numpy as np

from dashcam.amber import amber_runs, patch
from dashcam.indicators import analyze, features
from dashcam.lane_pass import crossings, stripes
from dashcam.media import frames, save
from tools.car_review import label, lamps


def interpolate(times, values, t, gap):
    i = bisect_left(times, t)
    if i < len(times) and abs(times[i] - t) < 1e-6:
        return values[i]
    if i == 0 or i == len(times) or times[i] - times[i - 1] > gap:
        return None
    return values[i - 1] + (values[i] - values[i - 1]) * (t - times[i - 1]) / (
        times[i] - times[i - 1]
    )


def review(video, out, number, event, boxes):
    times, lines = zip(*event)
    lines = np.array(lines)
    start, end = times[0], times[-1]
    mid = times[np.argmin(abs(lines[:, 0]))]
    direction = "right" if lines[0, 0] > 0 else "left"
    name = f"crossing-{number}"
    samples = []
    signals = []
    spots = []
    bt = sorted(boxes)
    bv = np.array([boxes[k] for k in bt])
    # Preserve presentation timestamps in the measurements. Replay uses nominal fps.
    from fractions import Fraction

    fps = float(
        Fraction(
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
                    str(video),
                ],
                text=True,
            ).strip()
        )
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
        str(out / f"{name}.mp4"),
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as pipe:
        for t, im, _ in frames(video, stop=end + 1.01):
            if t < start - 2:
                continue
            pos = interpolate(bt, bv, t, 0.151)
            view = cv.resize(im, (1280, 720), interpolation=cv.INTER_AREA)
            view[:70] = (22, 22, 22)
            label(
                view,
                f"{t:.2f} s   |   {direction.upper()} crossing candidate   |   {start:.1f} - {end:.1f} s",
                20,
                42,
            )
            levels = [None, None]
            readings = [None, None]
            if pos is not None:
                l, b, r, y = map(round, pos)
                w = r - l
                x = (l + r) // 2
                car = im[b:y, l:r].copy()
                if min(car.shape[:2]) >= 45:
                    spots.append((t, patch(car)))
                for side, ((a, c, d, e), value) in enumerate(lamps(car)):
                    levels[side] = value
                    roi = car[c:e, a:d]
                    if min(roi.shape[:2]) >= 8:
                        readings[side] = features(roi, value)
                    cv.rectangle(car, (a, c), (d, e), (0, 210, 255), 1)
                view[85:305, 20:400] = cv.resize(car, (380, 220))
                view[305:355, 20:400] = (22, 22, 22)
                label(view, f"L {levels[0]:.2%}    R {levels[1]:.2%} amber", 27, 338)
                view[85:355, 990:] = (22, 22, 22)
                label(view, direction.upper() + " indicator", 1000, 120)
                label(view, "Bright pixels", 1000, 165)
                label(view, "Side   Luma   Red", 1000, 200)
                for idx, reading in enumerate(readings):
                    if reading is not None:
                        side = "L" if idx == 0 else "R"
                        label(
                            view,
                            f"{side}        {reading[1]:3.0f}      {reading[2]:3.0f}",
                            1000,
                            240 + idx * 40,
                        )
                line = interpolate(times, lines, t, 0.15)
                cv.rectangle(im, (l, b), (r, y), (70, 255, 70), 2)
                cv.drawMarker(im, (x, y), (70, 255, 70), cv.MARKER_CROSS, 12, 2)
                if line is not None:
                    shift, slope, _, _, extent, _ = line
                    p = round(x + shift * w)
                    cv.line(
                        im,
                        (p, y),
                        (round(p + extent * w * slope), round(y + w * extent)),
                        (255, 220, 0),
                        2,
                    )
                    cv.circle(im, (p, y), 4, (255, 220, 0), -1)
                crop = im[max(0, b - w // 3) : y + w, max(0, x - 2 * w) : x + 2 * w]
                view[85:355, 440:980] = cv.resize(crop, (540, 270))
                view[365:] = cv.resize(im, (1280, 720))[365:]
                if abs(t - mid) < 0.5 / fps:
                    cv.imwrite(str(out / f"{name}.jpg"), view)
            signals.append([t, *readings])
            samples.append([t, *levels])
            pipe.stdin.write(view.tobytes())
    if pipe.returncode:
        raise RuntimeError("ffmpeg failed")
    valid = [row for row in samples if row[1] is not None]
    peaks = [max((row[j] for row in valid), default=None) for j in (1, 2)]
    result = analyze(signals, direction, start, end)
    wide = amber_runs(spots)
    save(
        out / f"{name}.json",
        {
            "geometry": event,
            "native_t_left_right": samples,
            "signal": result,
            "wide_amber_pulses": wide,
            "t_left_right_amber_luma_red": signals,
        },
    )
    summary = f"{direction.title()} indicator before crossing (2 s) — {result['before']['status']}. During crossing — {result['during']['status']}."
    if wide:
        summary = (
            "Wider search detected repeated amber flashes. Review the side before judging signal use. Fixed lamp regions — "
            + summary
        )
    for side, centers in result["blink_centers_s"].items():
        if centers:
            summary += (
                f" {side.title()} blink centers in seconds "
                + ", ".join(f"{t:.2f}" for t in centers)
                + "."
            )

    return f"## {number}. Moving {direction} · {start:.1f}–{end:.1f} s\n\nClosest center alignment at {mid:.1f} s. {len(event)} measured positions. [Marked clip]({name}.mp4) · [Center frame]({name}.jpg) · [Measurements]({name}.json)\n\nLamp coverage from {valid[0][0]:.2f} to {valid[-1][0]:.2f} s on {len(valid)}/{len(samples)} frames. Peak amber area was {peaks[0]:.2%} left and {peaks[1]:.2%} right.\n\n{summary}"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("video", type=Path)
    p.add_argument("tracks", type=Path)
    p.add_argument("track", type=int)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    rows = list(map(json.loads, args.tracks.read_text().splitlines()))
    boxes = {}
    records = []
    for (t, obs), (ts, im, _) in zip(rows, frames(args.video, 10), strict=True):
        if abs(t - ts) > 0.01:
            raise ValueError("Track timestamps mismatch")
        for z in obs:
            if z[4] != args.track or z[6] != 2:
                continue
            l, b, r, y = map(round, z[:4])
            if not (
                0 <= l < r <= im.shape[1]
                and 0 <= b < y <= im.shape[0]
                and min(r - l, y - b) >= 8
            ):
                continue
            boxes[t] = (l, b, r, y)
            if r - l >= 45:
                records.append(
                    (t, stripes(cv.cvtColor(im, cv.COLOR_BGR2GRAY), boxes[t]))
                )
    if not boxes:
        raise ValueError("No matching car track")
    args.out.mkdir(exist_ok=True, parents=True)
    events = crossings(records)
    report = [
        "# Lane crossing review",
        f"Track {args.track} · {len(events)} candidates. The cyan line estimates the road marking at the bottom of the green car box. Times span the marking moving from one edge to the other. Gaps over 150 ms are left unmarked.",
        "Yellow rectangles estimate rear lamp areas from interpolated boxes. The blink check looks for repeated changes in amber area, brightness or red intensity on one side. It discounts simultaneous changes on both sides. Small, hidden or washed-out lamps can obscure signals. Missing a blink does not prove that the indicator was off. Review the original before making a decision.",
    ]
    for i, event in enumerate(events, 1):
        report.append(review(args.video, args.out, i, event, boxes))
    (args.out / "crossings.md").write_text("\n\n".join(report) + "\n")
    print(*report, sep="\n")


if __name__ == "__main__":
    main()
