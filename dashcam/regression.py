"""Replay private regression cases and compare their unified timelines."""

import json
import math
import os
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

from .model import checksum


def replay_case(case, root, out):
    src = root / case["file"]
    name = case["name"]
    if checksum(src) != case["sha256"]:
        raise ValueError("Recording checksum mismatch")
    cmd = [
        sys.executable,
        "-m",
        "dashcam",
        "analyze",
        "--input",
        str(src),
        "--out",
        str(out / name),
        "--no-ocr",
    ]
    if case.get("masks"):
        cmd.append("--masks")
    with (out / f"{name}.log").open("x") as log:
        subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=True)


def validate(cases):
    if not isinstance(cases, list) or not cases:
        raise ValueError("Expected a nonempty array of cases")
    names = set()
    for case in cases:
        name = case["name"]
        if not re.fullmatch("[a-z0-9][a-z0-9_-]*", name) or name in names:
            raise ValueError(
                "Use unique lowercase case names with digits, underscores or hyphens"
            )
        names.add(name)
        path = Path(case["file"])
        if path.is_absolute() or ".." in path.parts or not path.name:
            raise ValueError(
                "Use a relative recording path under the manifest directory"
            )
        if not re.fullmatch("[a-f0-9]{64}", case["sha256"]):
            raise ValueError(f"Invalid sha256 for {name}")
        if set(case) - {
            "name",
            "file",
            "sha256",
            "masks",
            "expected",
            "exhaustive",
            "forbidden",
        }:
            raise ValueError(f"Unknown case field for {name}")
        if not isinstance(case.get("masks", False), bool):
            raise TypeError("masks must be a boolean")
        kinds = case.get("exhaustive", [])
        if not isinstance(kinds, list) or not all(
            isinstance(k, str) and k for k in kinds
        ):
            raise ValueError("exhaustive must list event kinds")
        for rules in (case["expected"], case.get("forbidden", [])):
            if not isinstance(rules, list):
                raise TypeError("Expected an array of event rules")
            for rule in rules:
                if (
                    set(rule) - {"kind", "start", "end", "status", "contains"}
                    or not isinstance(rule["kind"], str)
                    or not rule["kind"]
                    or rule.get("status")
                    not in (None, "candidate", "manual", "observation")
                    or not isinstance(rule.get("contains", ""), str)
                    or not 0 <= rule["start"] <= rule["end"] < math.inf
                ):
                    raise ValueError(f"Invalid event rule for {name}")


def matches(rule, item):
    return (
        rule["kind"] == item["kind"]
        and (not rule.get("status") or rule["status"] == item["status"])
        and rule.get("contains", "") in item.get("detail", "")
        and item["start"] <= rule["end"]
        and rule["start"] <= item["end"]
    )


def compare(case, items):
    """Maximum one-to-one matching, including point observations at either boundary."""
    rules = case["expected"]
    forbidden = {
        i
        for i, item in enumerate(items)
        if any(matches(r, item) for r in case.get("forbidden", []))
    }
    owners = {}

    def assign(j, seen):
        for i, item in enumerate(items):
            # An expected event has to reach the review list.
            if i in seen or i in forbidden or "aside" in item:
                continue
            if not matches(rules[j], item):
                continue
            seen.add(i)
            if i not in owners or assign(owners[i], seen):
                owners[i] = j
                return True
        return False

    for j in range(len(rules)):
        assign(j, set())
    missing = [rule for j, rule in enumerate(rules) if j not in owners.values()]
    extras = []
    for i, item in enumerate(items):
        if i in owners:
            continue
        if item["kind"] in case.get("exhaustive", []):
            forbidden.add(i)
        elif i not in forbidden and "aside" not in item:
            extras.append(item)
    checked = bool(rules or case.get("exhaustive") or case.get("forbidden"))
    return {
        "status": "FAIL" if missing or forbidden else "PASS" if checked else "UNSCORED",
        "actual": items,
        "matches": [{"expected": j, "actual": i} for i, j in owners.items()],
        "missed": missing,
        "false_positives": [items[i] for i in sorted(forbidden)],
        "unreviewed": extras,
    }


def check_vehicle_reports(summary, folder):
    """Check report references without treating any vehicle match as ground truth."""
    expected = {}
    for i, item in enumerate(summary["items"]):
        label = item.get("vehicle_id")
        if label is not None:
            expected.setdefault(label, []).append(i)
    vehicles = summary.get("vehicles", {})
    if not isinstance(vehicles, dict) or vehicles.keys() != expected.keys():
        raise ValueError("Vehicle list disagrees with timeline")
    for label, vehicle in vehicles.items():
        if not (folder / vehicle["report"]).is_file():
            raise ValueError("Missing vehicle report")
        if vehicle["item_indices"] != expected[label]:
            raise ValueError("Vehicle entries disagree with timeline")
        if "evidence_groups" not in vehicle:
            continue  # Earlier reports have a flat list of timeline indices.
        seen = set()
        for group in vehicle["evidence_groups"]:
            if not group["observations"]:
                raise ValueError("Empty vehicle evidence group")
            for refs in group["observations"]:
                if not refs:
                    raise ValueError("Empty vehicle observation")
                for index in refs:
                    if (
                        type(index) is not int
                        or index not in expected[label]
                        or index in seen
                    ):
                        raise ValueError(
                            "Invalid or repeated vehicle evidence reference"
                        )
                    if summary["items"][index]["evidence"] != group["evidence"]:
                        raise ValueError("Vehicle evidence disagrees with timeline")
                    seen.add(index)
        if seen != set(expected[label]):
            raise ValueError("Missing vehicle evidence reference")


def score(case, folder):
    summary = json.loads((folder / "summary.json").read_text())
    if summary["source_sha256"] != case["sha256"]:
        raise ValueError("Summary belongs to another recording")
    if not (folder / "report.md").is_file():
        raise ValueError("Missing recording report")
    check_vehicle_reports(summary, folder)
    for item in summary["items"]:
        if not (
            math.isfinite(item["start"]) and item["start"] <= item["end"] < math.inf
        ):
            raise ValueError("Invalid timeline interval")
        if (
            item["status"] not in ("candidate", "manual", "observation")
            or not item["kind"]
        ):
            raise ValueError("Invalid timeline entry")
        if not (folder / item["evidence"]).is_file():
            raise ValueError("Missing timeline evidence")
    return compare(case, summary["items"])


def describe(item):
    status = item.get("status", "any")
    return f"{item['kind']} ({status}) {item['start']:.2f}–{item['end']:.2f} s"


def report(rows, out, source):
    lines = [
        "# Local regression results",
        "",
        "These checks compare timeline entries with development expectations. They do not measure accuracy or confirm violations.",
        "Unreviewed entries are outside the declared checks. False positives count only forbidden events or excess entries for exhaustive kinds.",
        "",
        "| Case | Result | Expected | Actual | Matched | Missed | False positives | Unreviewed |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    columns = (
        "expected",
        "actual",
        "matches",
        "missed",
        "false_positives",
        "unreviewed",
    )
    details = []
    for row in rows:
        name = row["name"]
        folder = Path(os.path.relpath(source / name, out))
        status = row["status"]
        counts = " | ".join(
            str(len(row[key])) if key in row else "–" for key in columns
        )
        link = f"[{name}](<{folder}/report.md>)" if status != "ERROR" else name
        lines.append(f"| {link} | {status} | {counts} |")
        details.extend(["", f"## {name}", ""])
        if "error" in row:
            details.append(row["error"])
        for key in ("expected", "actual", "missed", "false_positives", "unreviewed"):
            for event in row.get(key, []):
                text = describe(event)
                if "evidence" in event:
                    text = f"[{text}](<{folder}/{event['evidence']}>)"
                if event.get("contains"):
                    text += f" · requires {event['contains']}"
                details.append(f"- {key.replace('_', ' ').title()} · {text}")
    complete = [r for r in rows if r["status"] != "ERROR"]
    totals = " | ".join(str(sum(len(r[key]) for r in complete)) for key in columns)
    lines.append(f"| **Completed** | {len(complete)}/{len(rows)} | {totals} |")
    (out / "report.md").write_text("\n".join(lines + details) + "\n")
    (out / "results.json").write_text(
        json.dumps(rows, indent=2, allow_nan=False) + "\n"
    )
    print("\n".join(lines[5:]))
    print(out / "report.md")


def run(manifest, out=None, *, jobs=1, rescore=None):
    if jobs < 1:
        raise ValueError("Use at least one worker")
    cases = json.loads(manifest.read_text())
    validate(cases)
    if rescore:
        prior = json.loads((rescore / "cases.json").read_text())
        profiles = {c["name"]: (c["sha256"], c.get("masks", False)) for c in prior}
    out = out or Path("runs") / datetime.now().strftime("regression-%Y%m%d-%H%M%S-%f")
    out.mkdir(parents=True, exist_ok=False)
    (out / "cases.json").write_text(json.dumps(cases, indent=2) + "\n")
    source = rescore or out

    def check(case):
        name = case["name"]
        print(f"Checking {name}", flush=True)
        row = {"name": name, "expected": case["expected"]}
        try:
            if not rescore:
                replay_case(case, manifest.parent, out)
            elif profiles.get(name) != (case["sha256"], case.get("masks", False)):
                raise ValueError(
                    "Recording or mask setting changed. Run fresh analysis."
                )
            row.update(score(case, source / name))
        except subprocess.CalledProcessError:
            row.update(status="ERROR", error=f"Analysis failed. See {name}.log")
        except (OSError, ValueError, KeyError, TypeError) as exc:
            row.update(status="ERROR", error=str(exc))
        print(f"{name} {row['status']}", flush=True)
        return row

    with ThreadPoolExecutor(jobs) as pool:
        rows = list(pool.map(check, cases))
    report(rows, out, source)
    if any(row["status"] == "ERROR" for row in rows):
        return 2
    return int(any(row["status"] == "FAIL" for row in rows))
