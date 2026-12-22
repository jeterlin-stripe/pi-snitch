import csv
import html
import json
from pathlib import Path

from .media import save


def ratio(a, b):
    return a / b if b else None


def wilson(k, n):
    if not n:
        return None
    p = k / n
    z = 1.96
    center = p + z * z / (2 * n)
    m = z * (p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5
    return [(center + s * m) / (1 + z * z / n) for s in (-1, 1)]


def match(label, p):
    if (
        label["drive"] != p["drive"]
        or label["direction"] != p["direction"]
        or label["class"] != p["class"]
    ):
        return False
    t = label["crossing_s"]
    if abs(p["crossing_s"] - t) > 1:
        return False
    at, x, y, u, v = min(p["boxes"], key=lambda b: abs(b[0] - t))
    return (
        abs(at - t) <= 0.21
        and x <= label["anchor_x"] <= u
        and y <= label["anchor_y"] <= v
    )


def score(labels, preds, hours):
    pairs = sorted(
        (abs(l["crossing_s"] - p["crossing_s"]), i, j)
        for i, l in enumerate(labels)
        for j, p in enumerate(preds)
        if match(l, p)
    )
    used = set()
    found = set()
    ties = []
    for err, i, j in pairs:
        if i in found or j in used:
            continue
        if any(
            e == err and (ii == i or jj == j) and (ii, jj) != (i, j)
            for e, ii, jj in pairs
        ):
            ties.append([i, j])
        found.add(i)
        used.add(j)
    fp = [p for j, p in enumerate(preds) if j not in used]
    fn = [l for i, l in enumerate(labels) if i not in found]
    n = len(labels)
    k = len(found)
    return (
        {
            "tp": k,
            "fp": len(fp),
            "fn": len(fn),
            "observable": n,
            "predictions": len(preds),
            "precision": ratio(k, len(preds)),
            "recall": ratio(k, n),
            "recall95": wilson(k, n),
            "false_per_hour": ratio(len(fp), hours),
            "duplicates": sum(any(match(l, p) for l in labels) for p in fp),
            "identity_ties": ties,
        },
        fp,
        fn,
    )


def evaluate(run, folder):
    metrics = json.loads((run / "metrics.json").read_text())
    sources = {
        r["video_id"]: r
        for r in json.loads((run / "manifest.json").read_text())
        if r.get("split") == metrics["split"]
    }
    intervals = []

    def read(name):
        with (folder / name).open() as f:
            return list(csv.DictReader(f))

    for r in read("reviewed.csv"):
        if r["video_id"] not in sources or r["review_complete"].lower() != "true":
            continue
        s = sources[r["video_id"]]
        a, b = float(r["start_s"]), float(r["end_s"])
        if not 0 <= a < b <= s["duration"] + 0.001:
            raise ValueError("Invalid reviewed interval")
        a += s["offset"]
        b = min(b + s["offset"], metrics["timelines"][s["drive"]])
        if a < b:
            intervals.append((s["drive"], a, b))
    merged = []
    for d, a, b in sorted(intervals):
        if merged and merged[-1][0] == d and merged[-1][2] >= a:
            merged[-1][2] = max(b, merged[-1][2])
        else:
            merged.append([d, a, b])

    def reviewed(e):
        return any(d == e["drive"] and a <= e["crossing_s"] < b for d, a, b in merged)

    hours = sum(b - a for d, a, b in merged) / 3600
    labels = []
    ambiguous = []
    for l in read("labels.csv"):
        if l["video_id"] not in sources:
            continue
        s = sources[l["video_id"]]
        l.update(
            drive=s["drive"],
            crossing_s=float(l["crossing_s"]) + s["offset"],
            anchor_x=float(l["anchor_x"]),
            anchor_y=float(l["anchor_y"]),
        )
        if l["status"] not in ("observable", "ambiguous"):
            raise ValueError("Unknown label status")
        if reviewed(l):
            (labels if l["status"] == "observable" else ambiguous).append(l)
    predictions = [
        json.loads(line) for line in (run / "events.jsonl").read_text().splitlines()
    ]
    raw = [p for p in predictions if reviewed(p)]
    preds = [
        p
        for p in raw
        if not any(match(l, p) for l in ambiguous) or any(match(l, p) for l in labels)
    ]
    queue = json.loads((run / "queue.json").read_text())
    queued = sum(
        max(0, min(b, q["end"]) - max(a, q["start"]))
        for d, a, b in merged
        for q in queue
        if q["drive"] == d
    )
    import yaml

    cfg = yaml.safe_load((run / "config.yaml").read_text())["event"]
    covered = sum(
        any(
            q["drive"] == l["drive"]
            and q["start"] <= max(0, l["crossing_s"] - cfg["pre"]) + 0.001
            and q["end"]
            >= min(metrics["timelines"][l["drive"]], l["crossing_s"] + cfg["post"])
            - 0.001
            for q in queue
        )
        for l in labels
    )
    report = {
        "reviewed_hours": hours,
        "ambiguous": len(ambiguous),
        "excluded_predictions": len(raw) - len(preds),
        "status": "unreviewed"
        if not hours
        else "pilot"
        if len(labels) < 30
        else "reviewed",
        "evidence_covered": covered,
        "evidence_coverage": ratio(covered, len(labels)),
        "uncertain_per_hour": ratio(sum(p["uncertain"] for p in preds), hours),
        "queued_minutes_per_hour": ratio(queued / 60, hours),
    }
    links = [
        "<!doctype html><meta charset=utf-8><title>Local review</title><h1>Review candidates and misses</h1>"
    ]
    for name, subset in [
        ("clean", [p for p in preds if not p["uncertain"]]),
        ("inclusive", preds),
    ]:
        result, fp, fn = score(labels, subset, hours)
        result["motorcycle"] = score(
            [l for l in labels if l["class"] == "motorcycle"],
            [p for p in subset if p["class"] == "motorcycle"],
            hours,
        )[0]
        report[name] = result
        for kind, items in [("FP", fp), ("FN", fn)]:
            for e in items:
                s = sources[e["video_id"]]
                t = e["crossing_s"] - s["offset"]
                uri = html.escape(Path(s["path"]).as_uri())
                links.append(
                    f'<p>{name} {kind} {e["video_id"]} <a href="{uri}#t={max(0, t - 10):.3f},{t + 5:.3f}">{t:.3f}s</a> {html.escape(e["direction"])}</p>'
                )
    (run / "review.html").write_text("\n".join(links))
    save(run / "evaluation.json", report)
    summary = json.dumps(report, indent=2).replace("null", "N/A")
    (run / "evaluation.md").write_text(
        "# Independent review\n\n    " + summary.replace("\n", "\n    ") + "\n"
    )
    print(summary)
