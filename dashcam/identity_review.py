"""Compare prompted same-vehicle labels with a completed offline regression."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from .identity import MIN_OVERLAP, Vehicles
from .straddle import box_overlap


def evaluate(label, original, current, tracks):
    """Use old indices only in the reviewed timeline. Match events by source time."""
    if (
        not label["source_sha256"]
        == original["source_sha256"]
        == current["source_sha256"]
    ):
        raise ValueError("Recording mismatch")
    expected = label["same_vehicle"]
    if label["question"] != "same_vehicle" or len(label["anchors"]) < 2:
        raise ValueError("Expected a same-vehicle comparison with at least two anchors")
    if expected is None:
        return "skipped", "Owner unsure"
    if type(expected) is not bool:
        raise ValueError("Expected true, false or null")
    ids = []
    for anchor in label["anchors"]:
        index = anchor["item_index"]
        if type(index) is not int or not 0 <= index < len(original["items"]):
            raise ValueError("Invalid original timeline index")
        old = original["items"][index]
        candidates = [
            e
            for e in current["items"]
            if all(e[k] == old[k] for k in ("kind", "detector", "start", "end"))
        ]
        if len(candidates) != 1:
            return "unresolved", "Missing or ambiguous event"
        item = candidates[0]
        vehicle = item.get("vehicle_id")
        if not vehicle:
            return "unresolved", item.get("association", {}).get("reason", "Unassigned")
        group = current["vehicles"][vehicle]
        a, b = group["interval_s"]
        t = anchor["time_s"]
        if not a <= t <= b:
            return "unresolved", "Anchor outside the assigned segment"
        # Use only this run's shared ID to retrieve the box. Never compare
        # numeric track IDs across runs or transfer the reviewed answer.
        boxes = [
            box for (k, _), box in tracks.at(t).items() if k == group["shared_track"]
        ]
        if len(boxes) != 1:
            return "unresolved", "No observed or interpolated box at anchor"
        if box_overlap(anchor["box_xyxy_px"], boxes[0]) < MIN_OVERLAP:
            return (
                "unresolved",
                "Assigned box does not cover the reviewed vehicle closely enough",
            )
        ids.append(vehicle)
    same = len(set(ids)) == 1
    return ("agree" if same == expected else "disagree"), (
        "Same group" if same else "Separate groups"
    )


def review(labels, run, out):
    paths = sorted(labels.glob("review-*.json"))
    if not paths:
        raise ValueError("No review labels found")
    pending = defaultdict(list)
    for path in paths:
        label = json.loads(path.read_text())
        pending[label["source_sha256"]].append((path.stem, label))

    results = []
    seen = set()
    for path in run.glob("*/summary.json"):
        current = json.loads(path.read_text())
        digest = current["source_sha256"]
        if digest not in pending:
            continue
        if digest in seen:
            raise ValueError("More than one case for a reviewed recording")
        seen.add(digest)
        tracks = Vehicles.read(path.parent / "tracks.jsonl")
        for name, label in pending[digest]:
            original = json.loads((Path(label["run"]) / "summary.json").read_text())
            status, reason = evaluate(label, original, current, tracks)
            results.append(
                {
                    "review": name,
                    "case": path.parent.name,
                    "same_vehicle": label["same_vehicle"],
                    "status": status,
                    "reason": reason,
                }
            )
    if pending.keys() - seen:
        raise ValueError("No analysis for a reviewed recording")
    results.sort(key=lambda row: row["review"])
    totals = Counter(row["status"] for row in results)
    out.mkdir(parents=True, exist_ok=False)
    lines = [
        "# Vehicle identity checks",
        "",
        "Prompted comparisons on development recordings. Multiple questions can use the same observation. These counts do not measure accuracy on new drives.",
        "",
        f"{totals['agree']} agreed · {totals['disagree']} disagreed · {totals['unresolved']} unresolved · {totals['skipped']} skipped",
        "",
        "| Review | Case | Owner | Result | Reason |",
        "|---|---|---|---|---|",
    ]
    for row in results:
        answer = {True: "Same", False: "Different", None: "Unsure"}[row["same_vehicle"]]
        lines.append(
            f"| {row['review']} | {row['case']} | {answer} | {row['status']} | {row['reason']} |"
        )
    (out / "report.md").write_text("\n".join(lines) + "\n")
    (out / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    print(dict(totals))
    return int(bool(totals["disagree"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--labels", type=Path, default=Path("data/labels/vehicle-identity")
    )
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    try:
        return review(args.labels, args.run, args.out)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
