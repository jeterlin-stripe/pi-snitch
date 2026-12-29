"""Conservative recording-local associations to continuous shared vehicle tracks."""

import json
from bisect import bisect_left
from collections import defaultdict

from .straddle import box_overlap

MAX_GAP = 0.16
MIN_OVERLAP = 0.60
MIN_MARGIN = 0.15


def relative_center(box, reference):
    """Center offset in units of the shared box width and height."""
    return tuple(
        ((box[i] + box[i + 2]) - (reference[i] + reference[i + 2]))
        / (2 * (reference[i + 2] - reference[i]))
        for i in (0, 1)
    )


class Vehicles:
    def __init__(self, rows):
        self.times = []
        self.frames = []
        self.segments = defaultdict(list)
        previous = {}
        excluded = set()
        for t, tracks in rows:
            frame = {}
            for left, top, right, bottom, raw, _, kind, _ in tracks:
                if kind not in (2, 5, 7) or right <= left or bottom <= top:
                    excluded.add((len(self.times), int(raw)))
                    continue
                track = int(raw)
                box = [left, top, right, bottom]
                parts = self.segments[track]
                if (
                    track not in previous
                    or t - self.times[-1] > MAX_GAP
                    or box_overlap(previous[track], box) < 0.30
                ):
                    parts.append([t, t])
                parts[-1][1] = t
                frame[track] = box
            self.times.append(t)
            self.frames.append(
                {(k, len(self.segments[k])): box for k, box in frame.items()}
            )
            previous = frame

        # Keep raw segments for interpolation and plate isolation. Only report
        # membership may span a short loss, never a synthetic box in the gap.
        self.links = {}
        self.gaps = defaultdict(list)
        self.spans = {}
        self.duplicates = {}
        for track, parts in self.segments.items():
            for n, (a, b) in enumerate(parts, 1):
                key = (track, n)
                start, end = bisect_left(self.times, a), bisect_left(self.times, b)
                if (
                    n > 1
                    and (start - 1, track) not in excluded
                    and self._reappeared(key, start)
                ):
                    root = self.links[track, n - 1]
                    self.gaps[root].append([self.spans[root][1], a])
                    self.spans[root][1] = b
                else:
                    root = key
                    self.spans[root] = [a, b]
                self.links[key] = root
                if len(parts) == 1 and 3 <= end - start + 1 and b - a <= 0.5:
                    parent = self._contained(key, start, end)
                    if parent:
                        self.duplicates[key] = parent

    def _reappeared(self, key, start):
        """One missed detection, three observations on each side, no rival."""
        track, n = key
        prev = (track, n - 1)
        left = start - 2
        if left < 2 or start + 2 >= len(self.frames):
            return False
        gap = self.times[start] - self.times[left]
        if (
            gap > 0.25
            or prev not in self.frames[left]
            or prev in self.frames[start - 1]
        ):
            return False
        if any(self.times[i] - self.times[i - 1] > MAX_GAP for i in (start - 1, start)):
            return False
        if prev not in self.frames[left - 2] or key not in self.frames[start + 2]:
            return False
        a, b = self.frames[left][prev], self.frames[start][key]
        if box_overlap(a, b) < MIN_OVERLAP:
            return False
        for frame in self.frames[left : start + 1]:
            for other, box in frame.items():
                if (
                    other[0] != track
                    and max(box_overlap(a, box), box_overlap(b, box)) >= 0.30
                ):
                    return False
        # Test short constant-velocity predictions in both directions.
        for i, j, k, target in ((left, left - 2, prev, b), (start, start + 2, key, a)):
            scale = gap / abs(self.times[i] - self.times[j])
            projected = [
                x + (x - y) * scale
                for x, y in zip(self.frames[i][k], self.frames[j][k])
            ]
            if (
                projected[2] <= projected[0]
                or projected[3] <= projected[1]
                or box_overlap(projected, target) < 0.45
            ):
                return False
        return True

    def _contained(self, key, start, end):
        """Ignore a short duplicate only when one longer track encloses it."""
        if not start or end + 1 >= len(self.frames):
            return None
        parents = self.frames[start - 1].keys() & self.frames[end + 1].keys()
        for frame in self.frames[start : end + 1]:
            parents = {
                other
                for other in parents
                if box_overlap(frame[key], frame[other]) >= 0.90
            }
        return next(iter(parents)) if len(parents) == 1 else None

    def _supported_gap(self, winner, last, t):
        if not winner or t - last > 0.5 + 1e-9:
            return False
        seen = 0
        for i in range(bisect_left(self.times, last), bisect_left(self.times, t)):
            frame = self.frames[i]
            box = next((v for k, v in frame.items() if self.links[k] == winner), None)
            if box is None:
                continue
            if any(
                self.links[k] != winner and box_overlap(v, box) >= 0.30
                for k, v in frame.items()
            ):
                return False
            seen += 1
        return seen >= 1

    @classmethod
    def read(cls, path):
        with path.open() as stream:
            return cls(json.loads(line) for line in stream)

    def at(self, t):
        i = bisect_left(self.times, t)
        if i < len(self.times) and self.times[i] == t:
            return self.frames[i]
        if not 0 < i < len(self.times):
            return {}
        a, b = self.frames[i - 1], self.frames[i]
        fraction = (t - self.times[i - 1]) / (self.times[i] - self.times[i - 1])
        return {
            k: [x + fraction * (y - x) for x, y in zip(a[k], b[k])]
            for k in a.keys() & b.keys()
        }

    def shared(self, track, start, end):
        if start > end:
            return None

        def segment(t):
            return next((self.links[k] for k in self.at(t) if k[0] == int(track)), None)

        key = segment(start)
        return key if key and key == segment(end) else None

    def match(self, samples):
        return self.compare(samples, {})

    def compare(self, samples, audit):
        """Record the first failed check or the weakest accepted box comparisons."""
        audit["samples"] = len(samples)
        if len(samples) < 2 or samples[-1][0] - samples[0][0] < 0.06:
            audit["reason"] = "Insufficient vehicle box history"
            return None
        winner = None
        for i, (t, box) in enumerate(samples):
            audit["failed_at_s"] = t
            if i:
                last, prev = samples[i - 1]
                overlap = box_overlap(prev, box)
                if t <= last or overlap < 0.30:
                    audit["reason"] = "Interrupted detector track"
                    return None
                if t - last > MAX_GAP:
                    if (
                        i < 2
                        or i + 1 >= len(samples)
                        or overlap < MIN_OVERLAP
                        or last - samples[i - 2][0] > MAX_GAP
                        or samples[i + 1][0] - t > MAX_GAP
                        or not self._supported_gap(winner, last, t)
                    ):
                        audit["reason"] = "Interrupted detector track"
                        return None
                    audit.setdefault("detector_gaps_s", []).append([last, t])
            frame = self.at(t)
            candidates = []
            for key, other in frame.items():
                score = box_overlap(box, other)
                parent = self.duplicates.get(key)
                if (
                    parent in frame
                    and box_overlap(box, frame[parent]) >= MIN_OVERLAP
                    and score >= MIN_OVERLAP
                ):
                    audit["duplicate_samples"] = audit.get("duplicate_samples", 0) + 1
                    continue
                candidates.append((score, key))
            scores = sorted(candidates, reverse=True)
            if not scores:
                audit["reason"] = "No shared vehicle box at this time"
                return None
            score, key = scores[0]
            audit["min_iou"] = min(audit.get("min_iou", 1), score)
            if score < MIN_OVERLAP:
                audit["reason"] = "Insufficient box overlap"
                return None
            if len(scores) > 1:
                margin = score - scores[1][0]
                audit["min_margin"] = min(audit.get("min_margin", 1), margin)
                if margin < MIN_MARGIN:
                    audit["reason"] = "Nearby vehicles have similar overlap"
                    return None
            if winner and winner != self.links[key]:
                audit["reason"] = "Best matching vehicle segment changed"
                return None
            winner = self.links[key]
            offset = relative_center(box, frame[key])
            if i == 0:
                initial = offset
            elif max(abs(a - b) for a, b in zip(initial, offset)) > 0.20:
                audit["reason"] = "Vehicle motion diverged"
                return None
        del audit["failed_at_s"]
        audit["reason"] = "Consistent box overlap and motion"
        return winner

    def associations(self, items):
        """Reject competing tracks from the same pass over the same interval."""
        keys = []
        claims = defaultdict(list)
        conflicts = set()
        for index, item in enumerate(items):
            audit = item["association"] = {}
            samples = item.get("_samples")
            key = None
            if samples is not None:
                key = self.compare(samples, audit)
                if key and (
                    samples[0][0] > item["start"] + MAX_GAP
                    or samples[-1][0] < item["end"] - MAX_GAP
                    or self.shared(key[0], item["start"], item["end"]) != key
                ):
                    audit["reason"] = "Incomplete coverage of the event"
                    key = None
                if key:
                    prior = claims[key, item["detector"]]
                    for j in prior:
                        other = items[j]
                        if other["end"] >= item["start"] and (
                            item.get("detector_track") is None
                            or item["detector_track"] != other.get("detector_track")
                        ):
                            conflicts.update((j, index))
                    prior.append(index)
            elif (
                item.get("detector") in ("cars", "oblique", "pedestrian", "regions", "waiting")
                and item.get("track") is not None
            ):
                key = self.shared(item["track"], item["start"], item["end"])
                audit["reason"] = (
                    "Continuous shared track"
                    if key
                    else "No single shared segment covers the event"
                )
            else:
                audit["reason"] = "No individual vehicle track"
            gaps = [
                [a, b]
                for a, b in self.gaps.get(key, ())
                if item["start"] <= a and b <= item["end"]
            ]
            if gaps:
                audit["shared_gaps_s"] = gaps
                if audit["reason"] == "Continuous shared track":
                    audit["reason"] = "Shared track linked across a brief loss"
            keys.append(key)
        for index in conflicts:
            items[index]["association"]["reason"] = (
                "Competing tracks from the same detector"
            )
            keys[index] = None
        return keys

    def group(self, items, plates):
        groups = {}
        for index, key in enumerate(self.associations(items)):
            item = items[index]
            item["vehicle_id"] = None
            if key is None:
                continue
            track, part = key
            label = f"V{track}.{part}"
            item["vehicle_id"] = label
            plate = plates.get(str(track), {})
            candidate = plate.get("candidate")
            votes = set(plate.get("votes", {})) | set(plate.get("angled_votes", {}))
            if len(self.segments[track]) != 1 or votes != {candidate}:
                candidate = None
            group = groups.setdefault(
                label,
                {
                    "shared_track": track,
                    "interval_s": self.spans[key],
                    "shared_gaps_s": self.gaps.get(key, []),
                    "plate_candidate": candidate,
                    "item_indices": [],
                },
            )
            group["item_indices"].append(index)
        return groups


def write_reports(out, groups, items):
    if not groups:
        return []
    folder = out / "vehicles"
    folder.mkdir()
    links = [
        "## Vehicles",
        "",
        "Estimated matches within this recording. Unassigned entries remain in the timeline.",
        "",
    ]
    for label, group in groups.items():
        path = folder / f"{label}.md"
        group["report"] = path.relative_to(out).as_posix()
        indices = group["item_indices"]
        links.append(
            f"- [{label}]({group['report']}) · {len(indices)} timeline entries"
        )
        lines = [
            f"# Vehicle {label}",
            "",
            f"Plate candidate · {group['plate_candidate'] or 'unresolved'}",
            "",
            "Estimated association only. Overlapping observations may describe the same maneuver. Check signal timing and visibility separately.",
            "",
            "[Recording timeline](../report.md)",
            "",
        ]
        gaps = set()
        duplicates = 0
        for i in indices:
            audit = items[i].get("association", {})
            gaps.update(map(tuple, audit.get("detector_gaps_s", [])))
            duplicates += audit.get("duplicate_samples", 0)
        for a, b in group.get("shared_gaps_s", []):
            if min(items[i]["start"] for i in indices) <= a and b <= max(
                items[i]["end"] for i in indices
            ):
                gaps.add((a, b))
        if gaps:
            times = ", ".join(f"{a:.2f}–{b:.2f} s" for a, b in sorted(gaps))
            lines.extend(
                [
                    f"Estimated identity across tracking gaps at {times}. Verify against the recording.",
                    "",
                ]
            )
        if duplicates:
            lines.extend(
                [
                    f"Possible duplicate boxes in {duplicates} comparisons. Check the vehicle against nearby traffic.",
                    "",
                ]
            )
        # A shared clip may show several distinct events. Keep their own times,
        # detector, status and detail even when the video only needs one link.
        evidence = defaultdict(dict)
        for i in indices:
            e = items[i]
            signature = tuple(
                e.get(k)
                for k in (
                    "start",
                    "end",
                    "kind",
                    "status",
                    "detector",
                    "detector_track",
                    "detail",
                )
            )
            evidence[e["evidence"]].setdefault(signature, []).append(i)
        group["evidence_groups"] = []
        for file, observations in evidence.items():
            group["evidence_groups"].append(
                {"evidence": file, "observations": list(observations.values())}
            )
            shared_video = len(observations) > 1 and file.endswith(".mp4")
            if shared_video:
                lines.extend([f"**[Shared video](../{file})**", ""])
            for refs in observations.values():
                e = items[refs[0]]
                kind = e["kind"].replace("_", " ")
                title = kind if shared_video else f"[{kind}](../{file})"
                repeat = f" · {len(refs)} identical entries" if len(refs) > 1 else ""
                lines.append(
                    f"- {e['start']:.2f}–{e['end']:.2f} s · **{e['status']}** · "
                    f"{title} · {e['detector']} · {e['detail']}{repeat}"
                )
            lines.append("")
        path.write_text("\n".join(lines) + "\n")
    return links + [""]
