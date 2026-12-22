"""Optional offline crossing-region review using a completed pedestrian run."""

import argparse
import json
import subprocess
from pathlib import Path

import cv2 as cv
import numpy as np

from .fusion import combine, extras
from .media import frames, save, scan
from .model import checksum
from .segment import MAP_MODEL, MAP_REVISION, Mapillary


def regions(pred):
    mask = np.uint8(pred[1] > 0.25)
    _, labels, stats, _ = cv.connectedComponentsWithStats(mask)
    keep = np.flatnonzero(stats[1:, 4] >= 24) + 1
    return np.where(np.isin(labels, keep), labels, 0)


def nearby(labels, point, shape):
    h, w = labels.shape
    x, y = point
    if x < 0 or x >= shape[1] or y < 0 or y >= shape[0]:
        return set()
    a, b = int(x * w / shape[1]), int(y * h / shape[0])
    return set(
        map(int, np.unique(labels[max(b - 2, 0) : b + 3, max(a - 2, 0) : a + 3]))
    ) - {0}


def pairs(labels, obs, shape):
    hits = []
    for pid, p in obs.items():
        if p["kind"] or p["box"][3] - p["box"][1] < 40:
            continue
        l, top, r, y = p["box"]
        x = (l + r) / 2
        here = nearby(labels, (x, y), shape)
        if not here:
            continue
        for vid, v in obs.items():
            if not v["kind"]:
                continue
            a, _, b, bottom = v["box"]
            edge = min(max(a, x), b)
            if abs(edge - x) > 2 * (y - top) or abs(bottom - y) > y - top:
                continue
            if here & nearby(labels, (edge, bottom), shape):
                hits.append((pid, vid))
    return hits


def panel(frame, labels, obs, hits, t):
    h, w = frame.shape[:2]
    mask = cv.resize(np.uint8(labels > 0), (w, h), interpolation=cv.INTER_NEAREST)
    painted = frame.copy()
    painted[mask > 0] = (255, 196, 15)
    image = cv.addWeighted(frame, 0.59, painted, 0.41, 0)
    cv.drawContours(
        image,
        cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)[0],
        -1,
        (255, 222, 35),
        3,
    )
    for key in dict.fromkeys(k for pair in hits for k in pair):
        obj = obs[key]
        a, b, x, y = obj["box"]
        color = (80, 255, 90) if not obj["kind"] else (0, 170, 255)
        cv.rectangle(image, (a, b), (x, y), color, 5)
        tag = ("P" if not obj["kind"] else "V") + key
        cv.putText(
            image,
            tag,
            (max(a, 0), max(b - 9, 36)),
            cv.FONT_HERSHEY_DUPLEX,
            1.1,
            color,
            3,
            cv.LINE_AA,
        )
    sheet = np.full((936, 1440, 3), (30, 22, 16), np.uint8)
    ratio = min(1440 / w, 810 / h)
    sw, sh = round(w * ratio), round(h * ratio)
    l = (1440 - sw) // 2
    sheet[63 : 63 + sh, l : l + sw] = cv.resize(
        image, (sw, sh), interpolation=cv.INTER_AREA
    )
    title = (
        "Nearby tracks"
        if hits
        else "Crosswalk mask"
        if mask.any()
        else "No crossing mask"
    )
    for text, pos, color in [
        (f"{t:05.2f} s   /   {title}", (25, 42), (250, 250, 250)),
        ("No stripe distance inferred", (990, 42), (220, 220, 220)),
        ("Predicted crossing", (25, 915), (255, 222, 35)),
        ("Person", (440, 915), (80, 255, 90)),
        ("Vehicle", (720, 915), (0, 170, 255)),
        ("IDs are local tracks", (1030, 915), (240, 240, 240)),
    ]:
        cv.putText(sheet, text, pos, cv.FONT_HERSHEY_DUPLEX, 0.88, color, 2, cv.LINE_AA)
    return sheet


def review(src, run, out, model, hz=2, include=()):
    data = json.loads((run / "review.json").read_text())
    digest = checksum(src)
    if digest != data["source_sha256"]:
        raise ValueError("Different source video")
    out.mkdir(parents=True, exist_ok=False)
    include = set(include) | extras(data["detections"])
    for e in data["candidates"]:
        for k in ("best", "tracked_min"):
            if k in e:
                include.add(round(e[k]["time_s"], 2))
    results = []
    command = [
        "ffmpeg",
        "-v",
        "error",
        "-n",
        "-f",
        "rawvideo",
        "-pixel_format",
        "bgr24",
        "-video_size",
        "1440x936",
        "-framerate",
        str(hz),
        "-i",
        "pipe:0",
        "-an",
        "-c:v",
        "libx264",
        "-crf",
        "16",
        "-pix_fmt",
        "yuv420p",
        str(out / "crosswalk.mp4"),
    ]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as proc:
        for i, ((t, obs), (actual, frame, _)) in enumerate(
            zip(data["detections"], frames(src, 10), strict=True)
        ):
            if abs(t - actual) > 1e-5:
                raise ValueError("Time mismatch")
            regular = i % (10 // hz) == 0
            if not regular and round(t, 2) not in include:
                continue
            scores = model.predict(frame)
            labels = regions(scores)
            hits = pairs(labels, obs, frame.shape)
            view = panel(frame, labels, obs, hits, t)
            if regular:
                proc.stdin.write(view.tobytes())
            record = {
                "time_s": t,
                "in_replay": regular,
                "area_fraction": float((labels > 0).mean()),
                "pairs": hits,
            }
            if hits or round(t, 2) in include:
                record["image"] = f"frame-{t:.2f}.png"
                if not cv.imwrite(str(out / record["image"]), view):
                    raise OSError("Image export failed")
            results.append(record)
    total = sum(r["in_replay"] for r in results)
    if proc.returncode or scan(out / "crosswalk.mp4")["frames"] != total:
        raise ValueError("Incomplete review")
    summary = {
        "model": MAP_MODEL,
        "revision": MAP_REVISION,
        "source_sha256": digest,
        "hz": hz,
        "samples": len(results),
        "replay_frames": total,
        "with_mask": sum(r["area_fraction"] > 0 for r in results),
        "with_pairs": sum(bool(r["pairs"]) for r in results),
    }
    output = {**summary, "observations": results}
    checks = combine(data, output)
    output["stripe_checks"] = checks
    save(out / "regions.json", output)
    lines = [
        "# Crosswalk region review",
        "",
        f"[Marked replay](crosswalk.mp4) · {summary['with_mask']} of {len(results)} samples with a predicted region · {summary['with_pairs']} samples with nearby tracks. Includes {len(results) - total} additional stills outside the replay cadence.",
        "",
        "Cyan shows the predicted crossing region. Green and orange boxes show possible pedestrian and vehicle pairs near the same region. The sample count does not represent incidents. No direction, clearance or failure to yield is established by these masks.",
        "",
    ]
    lines.extend(
        [
            "## Stripe checks",
            "",
            "Only pairs near the same predicted crossing region qualify for this check. Distance is an image estimate. Unresolved pairs remain available for manual review.",
            "",
        ]
    )
    for check in checks:
        if check["status"] in ("measured", "supported"):
            lines.append(
                f"- [{check['time_s']:.2f} s]({check['image']}) · P{check['person']} / V{check['vehicle']} · {check['intervals']:.2f} stripe intervals · {check.get('paint_source', 'direct')} paint"
            )
    lines.extend(["", "## All sampled stills", ""])
    for r in results:
        if "image" in r:
            details = ", ".join(f"P{p} / V{v}" for p, v in r["pairs"]) or "Context"
            if not r["in_replay"]:
                details += " · extra still"
            lines.append(f"- [{r['time_s']:.2f} s]({r['image']}) · {details}")
    (out / "report.md").write_text("\n".join(lines) + "\n")
    print(
        out, summary["samples"], summary["with_mask"], summary["with_pairs"], flush=True
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--hz", type=int, choices=(1, 2, 5, 10), default=2)
    parser.add_argument("--stills", nargs="*", type=float, default=[])
    args = parser.parse_args()
    review(args.input.resolve(), args.run, args.out, Mapillary(), args.hz, args.stills)
