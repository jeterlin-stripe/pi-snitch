"""Consolidate completed local detector outputs for a single recording."""

import argparse
import json
import os
from pathlib import Path
from urllib.parse import quote

import cv2 as cv
import numpy as np

from .fusion import combine, groups
from .media import frames, save
from .model import checksum
from .paint import axis, draw_paint, foot
from .stripe_gap import evidence_rank


def evidence(frame, obs, hit):
    p, v = obs[hit["person"]], obs[hit["vehicle"]]
    pitch = hit["pitch_px"]
    origin = foot(p["box"])
    along, normal = axis(hit.get("angle", 0))
    step = along * hit["direction"] * pitch
    h, w = frame.shape[:2]
    size = min(w, 2 * h, max(460, round(6 * pitch)))
    center = origin + step * 1.1
    x = int(np.clip(center[0] - size / 2, 0, w - size))
    y = int(np.clip(center[1] - size * 0.3, 0, h - size // 2))
    crop = frame[y : y + size // 2, x : x + size]
    image = cv.resize(crop, (1440, 720))

    def pt(a, b):
        return round((a - x) * 1440 / size), round((b - y) * 720 / (size // 2))

    for obj, color in ((p, (85, 255, 85)), (v, (0, 170, 255))):
        l, t, r, b = obj["box"]
        cv.rectangle(image, pt(l, t), pt(r, b), color, 4)
    draw_paint(image, p, pt)
    base = origin + normal * 0.55 * pitch
    red = (55, 55, 255)
    cv.line(image, pt(*base), pt(*(base + 3 * step)), red, 4)
    for i in range(4):
        tick = base + i * step
        cv.line(
            image,
            pt(*(tick - normal * 0.1 * pitch)),
            pt(*(tick + normal * 0.1 * pitch)),
            red,
            4,
        )
    result = cv.copyMakeBorder(
        image, 60, 60, 0, 0, cv.BORDER_CONSTANT, value=(30, 22, 16)
    )
    for text, ypos in [
        (
            f"{hit['time_s']:.2f} s    /    Estimated gap {hit['intervals']:.2f} stripe intervals    /    {hit.get('paint_source', 'direct')} paint",
            40,
        ),
        (
            "Green   person       Orange   vehicle       Cyan   bars       Red   three-interval reference",
            820,
        ),
    ]:
        cv.putText(
            result,
            text,
            (20, ypos),
            cv.FONT_HERSHEY_DUPLEX,
            0.88,
            (245, 245, 245),
            2,
            cv.LINE_AA,
        )
    return result


def build(
    src,
    out,
    *,
    pedestrian=None,
    regions=None,
    lines=None,
    wheel=None,
    straddle=None,
    unified=None,
):
    digest = checksum(src)
    items = []
    stills = {}
    reports = []

    def rel(path):
        return quote(os.path.relpath(path, out), safe="/.-_")

    def read(run, name, key="source_sha256"):
        data = json.loads((run / name).read_text())
        if data[key] != digest:
            raise ValueError(f"Wrong recording in {run}")
        reports.append(rel(run / "report.md"))
        return data

    def add(kind, start, end, path, detail="", status="candidate"):
        items.append(
            {
                "kind": kind,
                "start": start,
                "end": end,
                "evidence": rel(path),
                "detail": detail,
                "status": status,
            }
        )

    if lines:
        manifest = json.loads((lines / "manifest.json").read_text())
        row = next((r for r in manifest if r.get("video_id") == digest[:20]), None)
        if not row:
            raise ValueError("Different centerline source")
        reports.append(rel(lines / "report.md"))
        events = json.loads((lines / "centerline-review.json").read_text())
        events.extend(
            json.loads(line)
            for line in (lines / "events.jsonl").read_text().splitlines()
            if line
        )
        for e in events:
            if e["video_id"] != digest[:20]:
                continue
            add(
                e.get("kind", "lane_change"),
                e["crossing_s"] - row["offset"],
                e["settled_s"] - row["offset"],
                lines / e.get("clip", "report.md"),
                e.get("reason", ""),
                "manual"
                if unified and (e.get("uncertain") or e.get("layout_uncertain"))
                else "candidate",
            )
    if wheel:
        for e in read(wheel, "wheel.json", "sha256")["candidates"]:
            add(
                "Possible tire overlap",
                e["start"],
                e["end"],
                wheel / "wheel-review.mp4",
                f"{e['wheel']} wheel · {e['stripe']} stripe",
            )
    if straddle:
        for e in read(straddle, "straddle.json", "sha256")["candidates"]:
            add(
                "Double white straddling",
                e["start_s"],
                e["end_s"],
                straddle / e["image"],
                f"{len(e['observation_indices'])} observations",
            )
    if regions and not pedestrian:
        raise ValueError("Include pedestrian run for mask review")
    checks = []
    if pedestrian:
        data = read(pedestrian, "review.json")
        if regions:
            masks = read(regions, "regions.json")
            checks = combine(data, masks)

        def measured(best, start, end, detail):
            path = (
                out / f"gap-{best['time_s']:.2f}-{best['person']}-{best['vehicle']}.png"
            )
            stills.setdefault(best["time_s"], []).append((best, path))
            add(
                "Pedestrian clearance",
                start,
                end,
                path,
                f"Estimated {best['intervals']:.2f} stripe intervals at {best['time_s']:.2f} s · {detail}",
            )

        for i, e in enumerate(data["candidates"], 1):
            if "best" not in e:
                add(
                    "Pedestrian visibility gap",
                    e["before_s"],
                    e["after_s"],
                    pedestrian / f"review-{i}.mp4",
                    "No measured clearance",
                    "manual",
                )
                continue
            m = e["best"]
            pid = (
                e["person_before"]
                if m["time_s"] <= e["before_s"]
                else e["person_after"]
            )
            supported = any(
                c["status"] == "supported"
                and c["time_s"] == m["time_s"]
                and c["person"] == str(pid)
                and c["vehicle"] == str(e["vehicle"])
                for c in checks
            )
            measured(
                {**m, "person": str(pid), "vehicle": str(e["vehicle"])},
                min(e["before_s"], m["time_s"]),
                max(e["after_s"], m["time_s"]),
                ("mask supported" if supported else "stripe check only")
                + " · direction from "
                + m["direction_source"],
            )
        for group in groups(checks):
            best = min(group, key=evidence_rank)
            measured(
                best,
                group[0]["time_s"],
                group[-1]["time_s"],
                "shared mask · stripe-relative motion · "
                + best["paint_source"]
                + " paint",
            )
        unresolved = [c for c in checks if c["status"] == "review"]
        if unresolved:
            add(
                "Unmeasured crosswalk proximity",
                unresolved[0]["time_s"],
                unresolved[-1]["time_s"],
                regions / "report.md",
                f"{len(unresolved)} track pairs across {len({c['time_s'] for c in unresolved})} samples · "
                + ", ".join(sorted({c["reason"] for c in unresolved})),
                "manual",
            )
    if not reports:
        raise ValueError("Select at least one completed detector run")
    if unified is None:
        out.mkdir(parents=True, exist_ok=False)
    else:
        if unified["source_sha256"] != digest:
            raise ValueError("Recording changed during analysis")
        items.extend(unified["events"])
        reports.extend(unified["reports"])
    if stills:
        observations = dict(data["detections"])
        for t, frame, _ in frames(src, 10):
            for hit, path in stills.pop(t, []):
                if not cv.imwrite(str(path), evidence(frame, observations[t], hit)):
                    raise OSError(path)
        if stills:
            raise ValueError("Missing source timestamps")
    items.sort(key=lambda e: e["start"])
    save(
        out / "summary.json",
        {
            "source_sha256": digest,
            "recording": src.name,
            "items": items,
            **(
                {"plates": unified["plates"], "coverage": unified["coverage"]}
                if unified
                else {}
            ),
            "checks": checks,
            "reports": reports,
        },
    )
    text = [
        f"# {src.name}",
        "",
        "Only the linked detector runs are included. Multiple signals can describe one event. Image estimates require review.",
        "",
    ]
    if unified:
        text.extend(
            [
                "## Coverage",
                "",
                *["- " + s for s in unified["coverage"]],
                "",
                "## Plate candidates",
                "",
            ]
        )
        for track, plate in unified["plates"].items():
            readings = []
            for key, label in (("votes", "rear"), ("angled_votes", "angled")):
                if plate.get(key):
                    counts = ", ".join(f"{s} × {n}" for s, n in plate[key].items())
                    readings.append(f"{label} readings: {counts}")
            text.append(
                f"- Car {track} · **{plate['candidate'] or 'unresolved'}** · "
                + " · ".join(readings)
            )
        if not unified["plates"]:
            text.append("No usable readings.")
        text.extend(
            [
                "",
                "## Timeline",
                "",
                "Times are relative to the recording. Each row is a separate observation.",
                "",
            ]
        )
        if not items:
            text.append("No review events found.")
        for event in items:
            text.append(
                f"- {event['start']:.2f}–{event['end']:.2f} s · **{event['status']}** · [{event['kind'].replace('_', ' ')}]({event['evidence']}) · {event['detail']}"
            )
        text.append("")
    else:
        for status, title in (
            ("candidate", "Review candidates"),
            ("manual", "Manual checks without clearance measurements"),
        ):
            text.extend(["## " + title, ""])
            matches = [e for e in items if e["status"] == status]
            if not matches:
                text.append("None from the included runs.")
            for e in matches:
                text.append(
                    f"- [{e['start']:.2f}–{e['end']:.2f} s · {e['kind'].replace('_', ' ')}]({e['evidence']}) · {e['detail']}"
                )
            text.append("")
    text.extend(
        ["## Detector reports", ""]
        + [
            f"- [{r.rsplit('/', 1)[0] if unified else r.split('/')[-2]}]({r})"
            for r in reports
        ]
    )
    (out / "report.md").write_text("\n".join(text) + "\n")
    return items


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", dest="src", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    for key in ["pedestrian", "regions", "lines", "wheel", "straddle"]:
        parser.add_argument("--" + key, type=Path)
    build(**vars(parser.parse_args()))
