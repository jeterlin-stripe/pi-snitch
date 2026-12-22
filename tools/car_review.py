"""Local 10 Hz car review from timestamped ByteTrack detections."""

import argparse
import json
import subprocess
from pathlib import Path

import cv2 as cv
import yaml

from dashcam.media import frames, save
from dashcam.model import Detector
from dashcam.plate import consensus, normalize, read_rear


def lamps(car):
    h, w = car.shape[:2]
    for a, b in ((0.03, 0.31), (0.69, 0.98)):
        x, y, r, d = round(w * a), round(h * 0.26), round(w * b), round(h * 0.61)
        roi = car[y:d, x:r]
        mask = cv.inRange(
            cv.cvtColor(roi, cv.COLOR_BGR2HSV), (7, 65, 135), (35, 255, 255)
        )
        yield (x, y, r, d), round(cv.countNonZero(mask) / mask.size, 5)


def bursts(samples):
    starts = []
    last = None
    active = False
    for t, level in samples:
        if last is None or t - last > 0.16:
            active = False
            last = None
        if level >= 0.02 and last is not None and not active:
            starts.append(last)
            active = True
        last = t if level >= 0.02 else None
    return starts


def label(im, s, x, y):
    cv.putText(
        im, s, (x, y), cv.FONT_HERSHEY_SIMPLEX, 0.72, (255, 255, 255), 2, cv.LINE_AA
    )


def track_rows(video):
    detector = Detector(yaml.safe_load(Path("configs/baseline.yaml").read_text()))
    detector.reset()
    for t, frame, _ in frames(video, 10):
        boxes = (
            detector.net.predict(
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
        yield [t, detector.track(boxes).tolist()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("tracks", type=Path)
    parser.add_argument("track", type=int)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    if not args.tracks.exists():
        content = "".join(json.dumps(row) + "\n" for row in track_rows(args.video))
        with args.tracks.open("x") as cache:
            cache.write(content)
    rows = [json.loads(line) for line in args.tracks.read_text().splitlines()]
    readings = []
    samples = []
    cmd = [
        "ffmpeg",
        "-loglevel",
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
        "17",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(out / "review.mp4"),
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as enc:
        for (t, obs), (ts, im, _) in zip(rows, frames(args.video, 10), strict=True):
            if abs(t - ts) > 0.01:
                raise ValueError("Track timestamps mismatch")
            view = cv.resize(im, (1280, 720), interpolation=cv.INTER_AREA)
            cv.rectangle(view, (0, 0), (1280, 55), (20, 20, 20), -1)
            label(
                view,
                f"{t:05.1f}s    Car track {args.track}    |    Rear lamp review",
                20,
                36,
            )
            box = next((z for z in obs if z[4] == args.track and z[6] == 2), None)
            if box:
                l, b, r, y = map(round, box[:4])
                l, b = max(0, l), max(0, b)
                r, y = min(im.shape[1], r), min(im.shape[0], y)
                if r - l < 8 or y - b < 8:
                    enc.stdin.write(view.tobytes())
                    continue
                car = im[b:y, l:r].copy()
                raw = list(read_rear(car)) if r - l >= 165 else []
                readings.extend((t, s) for s in raw)
                levels = []
                for (x1, y1, x2, y2), level in lamps(car):
                    levels.append(level)
                    cv.rectangle(car, (x1, y1), (x2, y2), (0, 200, 255), 1)
                samples.append((t, *levels))
                sx, sy = 1280 / im.shape[1], 720 / im.shape[0]
                cv.rectangle(
                    view,
                    (int(l * sx) - 4, int(b * sy) - 4),
                    (int(r * sx) + 4, int(y * sy) + 4),
                    (90, 255, 100),
                    2,
                )
                height = min(300, round(420 * car.shape[0] / car.shape[1]))
                view[60 : 60 + height, 10:430] = cv.resize(car, (420, height))
                cv.rectangle(
                    view, (10, 60 + height), (430, 105 + height), (20, 20, 20), -1
                )
                label(
                    view,
                    "Amber   L {:.1f}%    R {:.1f}%".format(
                        *tuple(v * 100 for v in levels)
                    ),
                    20,
                    91 + height,
                )
                if any(normalize(s) for s in raw):
                    cv.imwrite(str(out / f"read-{t:.1f}.jpg"), view)
            enc.stdin.write(view.tobytes())
    if enc.returncode or not samples:
        raise RuntimeError("Encoding failed or no car samples")
    plate, votes = consensus(readings)
    hits = [bursts([(row[0], row[j]) for row in samples]) for j in (1, 2)]
    save(
        out / "measurements.json",
        {
            "candidate": plate,
            "votes": votes,
            "ocr": readings,
            "amber_t_left_right": samples,
            "burst_starts": hits,
        },
    )
    lines = [
        "# Car review",
        f"Track {args.track} · {len(samples)} car samples at 10 Hz · [marked replay](review.mp4)",
        f"Plate candidate **{plate or 'unresolved'}**. Unambiguous frame votes {votes}.",
        (
            "No sustained amber detected on either side."
            if not any(hits)
            else f"Amber onset times in seconds. Left {hits[0]}, right {hits[1]}."
        )
        + " Detection requires at least 2% amber in the estimated lamp area for two consecutive samples.",
        "Yellow boxes mark estimated lamp areas. The percentage is the fraction of bright amber pixels. Small or hidden lamps, red signals and exposure can defeat this check. Lane change and signal use require manual review.",
        "[Raw OCR and lamp measurements](measurements.json)",
        "|Time|OCR|Candidate|",
        "|---|---|---|",
    ]
    lines.extend(
        f"|[{t:.1f}](read-{t:.1f}.jpg)|{s}|{normalize(s)}|"
        for t, s in dict.fromkeys(readings)
        if normalize(s)
    )
    (out / "report.md").write_text(
        "\n\n".join(lines[:6]) + "\n\n" + "\n".join(lines[6:]) + "\n"
    )
    print(plate, votes, hits)


if __name__ == "__main__":
    main()
