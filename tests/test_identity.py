import json

import pytest

from dashcam.identity import Vehicles, write_reports
from dashcam.model import checksum
from dashcam.summary import build


def box(x):
    return [x, 10, x + 100, 80]


def car(k, x, kind=2):
    return [*box(x), k, 0.8, kind, 0]


def test_moving_truck_changes_class_and_native_samples_interpolate():
    vehicles = Vehicles(
        [
            (0, [car(2, 0), car(3, 100)]),
            (0.12, [car(2, 30, 7), car(3, 90)]),
            (0.21, [car(2, 60, 5), car(3, 90)]),
        ]
    )
    assert vehicles.match([(0.04, box(10)), (0.12, box(30)), (0.18, box(50))]) == (2, 1)
    assert vehicles.match([(0, box(0))]) is None
    assert vehicles.match([(0, box(0)), (0.12, box(90))]) is None
    assert vehicles.match([(0, box(0)), (0.21, box(60))]) is None
    assert vehicles.match([(0.12, box(30)), (0.21, box(75))]) is None
    assert vehicles.match([(0.18, box(50)), (0.25, box(70))]) is None


@pytest.mark.parametrize("middle", [[], [car(1, 200)], [car(1, 0, 3)], [car(2, 0)]])
def test_track_loss_or_jump_never_bridges_identity_or_transfers_votes(middle):
    v = Vehicles([(0, [car(1, 0)]), (0.1, middle), (0.2, [car(1, 0)])])
    items = [
        {"detector": "cars", "start": a, "end": b, "track": 1}
        for a, b in [(0, 0), (0, 0.2), (0.2, 0.2)]
    ]
    groups = v.group(items, {"1": {"candidate": "ABC-1234", "votes": {"ABC-1234": 4}}})
    assert len(groups) == 2
    assert items[1]["vehicle_id"] is None
    assert not any(g["plate_candidate"] for g in groups.values())
    assert not v.at(0.05)


def test_competing_tracks_same_pass_abstain():
    v = Vehicles([(0, [car(1, 0)]), (0.1, [car(1, 0)])])
    items = [
        {
            "detector": "lines",
            "detector_track": k,
            "start": 0,
            "end": 0.1,
            "_samples": [(0, box(k)), (0.1, box(k))],
        }
        for k in (1, 2)
    ]
    assert v.group(items, {}) == {}
    assert all("Competing tracks" in i["association"]["reason"] for i in items)


def test_report_links_across_passes_with_independent_ids_and_rotated_video(tmp_path):
    src = tmp_path / "demo.mp4"
    src.write_bytes(b"test")
    digest = checksum(src)
    out = tmp_path / "review"
    lines = out / "lines"
    lines.mkdir(parents=True)
    (out / "tracks.jsonl").write_text(
        "".join(json.dumps([t, [car(1, 0), car(2, 100)]]) + "\n" for t in [0, 0.1, 0.2])
    )
    (lines / "manifest.json").write_text(
        json.dumps(
            [
                {
                    "video_id": digest[:20],
                    "width": 100,
                    "height": 200,
                    "rotation": 90,
                    "offset": 0,
                }
            ]
        )
    )
    event = {
        "video_id": digest[:20],
        "crossing_s": 0,
        "settled_s": 0.2,
        "track_id": "1-1",
        "boxes": [[t, 0.5, 0.1, 1, 0.8] for t in [0, 0.1, 0.2]],
    }
    event["class"] = "truck"
    (lines / "centerline-review.json").write_text("[]")
    (lines / "events.jsonl").write_text(json.dumps(event))
    wheel = out / "wheel"
    wheel.mkdir()
    hit = {"track": "1-2", "wheel": "left", "stripe": "right"}
    (wheel / "wheel.json").write_text(
        json.dumps(
            {
                "sha256": digest,
                "candidates": [dict(hit, start=0, end=0.2)],
                "observations": [
                    dict(hit, time_s=t, box=box(0)) for t in [0, 0.1, 0.2]
                ],
            }
        )
    )

    def entry(kind, status, track):
        return {
            "kind": kind,
            "track": track,
            "status": status,
            "start": 0,
            "end": 0.2,
            "detector": "cars" if track == 1 else "oblique",
            "evidence": "demo.jpg",
            "detail": "estimate",
        }

    unified = {
        "source_sha256": digest,
        "coverage": [],
        "reports": [],
        "events": [
            entry("Double yellow crossing", "candidate", 2),
            entry("Double white crossing", "manual", 2),
            entry("Amber flashes", "observation", 1),
        ],
        "plates": {
            "2": {
                "candidate": "ABC-1234",
                "votes": {"ABC-1234": 4},
                "angled_votes": {"XYZ-1234": 1},
            }
        },
    }
    build(src, out, lines=lines, wheel=wheel, unified=unified)
    data = json.loads((out / "summary.json").read_text())
    groups = data["vehicles"]
    assert groups["V2.1"]["item_indices"] == [0, 2, 3]
    assert groups["V1.1"]["item_indices"] == [1, 4]
    assert groups["V2.1"]["plate_candidate"] is None
    report = (out / groups["V2.1"]["report"]).read_text()
    assert "**manual** · [Double white crossing](../demo.jpg)" in report
    assert "**candidate** · [Double yellow crossing]" in report
    assert "Amber flashes" not in report
    assert "_samples" not in (out / "summary.json").read_text()


def test_opposing_motion_despite_overlapping_boxes():
    v = Vehicles([(0, [car(1, 0)]), (0.1, [car(1, 15)])])
    assert v.match([(0, box(15)), (0.1, box(0))]) is None


def test_single_frame_straddle_stays_unassigned_and_crop_can_match():
    v = Vehicles([(0, [car(1, 0)]), (0.1, [car(1, 15)])])
    items = [
        {"detector": "straddle", "start": 0, "end": 0, "_samples": [(0, box(0))]},
        {
            "detector": "crop",
            "start": 0,
            "end": 0.1,
            "_samples": [(0, box(0)), (0.1, box(15))],
        },
    ]
    groups = v.group(items, {"1": {"candidate": "ABC-1234", "votes": {"ABC-1234": 3}}})
    assert items[0]["vehicle_id"] is None
    assert groups["V1.1"]["item_indices"] == [1]
    assert groups["V1.1"]["plate_candidate"] == "ABC-1234"


def test_large_timestamp_gap_and_incomplete_event_coverage():
    v = Vehicles([(t, [car(1, 0)]) for t in (0, 0.1, 0.4, 0.5, 0.6, 0.7, 0.8)])
    assert not v.at(0.2)
    assert v.shared(1, 0, 0.4) is None
    items = [
        {
            "detector": "lines",
            "start": 0.4,
            "end": 0.8,
            "_samples": [(0.4, box(0)), (0.5, box(0))],
        },
        {"detector": "wheel", "track": 1, "start": 0.5, "end": 0.6},
    ]
    assert not v.group(items, {})


def test_report_shares_clip_without_merging_different_observations(tmp_path):
    event = {
        "start": 1.0,
        "end": 1.3,
        "kind": "Possible tire overlap",
        "status": "candidate",
        "detector": "wheel",
        "detector_track": "1-4",
        "detail": "left stripe",
        "evidence": "wheel/review.mp4",
    }
    items = [
        event,
        event.copy(),
        dict(event, detail="right stripe"),
        dict(event, status="manual"),
        dict(event, start=2, end=2.5),
        dict(event, evidence="wheel/another.mp4"),
    ]
    vehicle = {"plate_candidate": None, "item_indices": list(range(len(items)))}
    write_reports(tmp_path, {"V2.1": vehicle}, items)
    page = (tmp_path / vehicle["report"]).read_text()
    assert page.count("(../wheel/review.mp4)") == 1
    assert "2 identical entries" in page
    assert "right stripe" in page and "**manual**" in page and "2.00–2.50" in page
    assert vehicle["evidence_groups"] == [
        {"evidence": "wheel/review.mp4", "observations": [[0, 1], [2], [3], [4]]},
        {"evidence": "wheel/another.mp4", "observations": [[5]]},
    ]


def test_audit_distinguishes_competing_boxes_from_missing_observations():
    v = Vehicles([(0, [car(1, 0)]), (0.1, [car(1, 0), car(2, 2)])])
    items = [
        {
            "detector": "crop",
            "start": 0,
            "end": 0.1,
            "_samples": [(0, box(0)), (0.1, box(0))],
        },
        {"detector": "regions", "start": 0, "end": 0.1},
    ]
    assert not v.group(items, {})
    audit = items[0]["association"]
    assert audit["failed_at_s"] == 0.1
    assert audit["min_iou"] == 1 and audit["min_margin"] < 0.15
    assert "similar overlap" in audit["reason"]
    assert items[1]["association"] == {"reason": "No individual vehicle track"}


def test_audit_reports_weakest_overlap_and_no_failed_time_on_success():
    v = Vehicles([(0, [car(1, 0)]), (0.1, [car(1, 5)])])
    item = {
        "detector": "wheel",
        "start": 0,
        "end": 0.1,
        "_samples": [(0, box(0)), (0.1, box(0))],
    }
    assert v.group([item], {})
    assert item["association"]["min_iou"] == pytest.approx(95 / 105)
    assert "failed_at_s" not in item["association"]


def test_one_missed_detection_links_motion_without_inventing_boxes_or_plate():
    v = Vehicles([(i / 10, [] if i == 3 else [car(1, 5 * i)]) for i in range(7)])
    assert v.at(0.3) == {}
    assert v.at(0.25) == {}
    events = [
        {"detector": "cars", "track": 1, "start": 0.1, "end": 0.5},
        {
            "detector": "lines",
            "start": 0.1,
            "end": 0.5,
            "_samples": [(i / 10, box(i * 5)) for i in (0, 1, 2, 4, 5, 6)],
        },
    ]
    groups = v.group(events, {"1": {"candidate": "ABC-1234", "votes": {"ABC-1234": 9}}})
    assert groups["V1.1"]["item_indices"] == [0, 1]
    assert groups["V1.1"]["plate_candidate"] is None
    assert events[0]["association"]["shared_gaps_s"] == [[0.2, 0.4]]
    assert events[1]["association"]["detector_gaps_s"] == [[0.2, 0.4]]
    assert v.shared(1, 0.3, 0.6) is None


@pytest.mark.parametrize(
    "fault", ["rival", "jump", "direction", "class", "two_missing", "decode_gap"]
)
def test_disrupted_or_ambiguous_trajectory_stays_split(fault):
    rows = [(i / 10, [] if i == 3 else [car(1, 0)]) for i in range(8)]
    if fault == "rival":
        rows[3][1].append(car(2, 5))
    elif fault == "jump":
        for i in range(4, 8):
            rows[i][1][0] = car(1, 70)
    elif fault == "direction":
        rows[0][1][0] = car(1, 60)
        rows[1][1][0] = car(1, 30)
    elif fault == "class":
        rows[3][1].append(car(1, 0, 0))
    elif fault == "two_missing":
        rows[4][1].clear()
    else:
        rows.pop(3)
    v = Vehicles(rows)
    assert v.shared(1, 0.1, 0.7) is None
    assert v.shared(1, 0, 0.2) != v.shared(1, 0.5, 0.7)


def test_replay_loss_requires_support_from_shared_track_and_both_sides():
    rows = [(i / 10, [car(3, i)]) for i in range(8)]
    samples = [(i / 10, box(i)) for i in (0, 1, 6, 7)]
    v = Vehicles(rows)
    assert v.match(samples) == (3, 1)
    assert not v.match(samples[:-1])
    assert not v.match(samples[1:])
    rows[3][1].append(car(5, 7))
    assert not Vehicles(rows).match(samples)


@pytest.mark.parametrize("fault", ["none", "separates", "short", "persists", "third"])
def test_temporary_duplicate_must_remain_nearly_identical_and_contained(fault):
    rows = [(i / 10, [car(3, i)]) for i in range(7)]
    for i in (2, 3, 4):
        rows[i][1].append(car(4, i + 1))
    if fault == "separates":
        rows[4][1][1] = car(4, 25)
    elif fault == "short":
        rows[4][1].pop()
    elif fault == "persists":
        rows[5][1].append(car(4, 6))
        rows[6][1].append(car(4, 7))
    elif fault == "third":
        for i, (_, cars) in enumerate(rows):
            cars.append(car(5, i + 2))
    audit = {}
    winner = Vehicles(rows).compare([(i / 10, box(i)) for i in range(7)], audit)
    if fault == "none":
        assert winner == (3, 1) and audit["duplicate_samples"] == 3
    else:
        assert winner is None
