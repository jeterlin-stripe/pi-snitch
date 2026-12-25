import json

import numpy as np

from dashcam import triage
from dashcam.regression import compare
from dashcam.triage import LANE, NO_LINE, NO_MARK, PASSED, SIGNAL, STANDING, Scene

VEHICLES = {"V7.1": {"shared_track": 7}}


def box(middle, width, bottom=600, key=7):
    """A vehicle box in a 1920-pixel frame, given as fractions of image width."""
    w = 1920 * width
    x = 1920 * middle
    return [x - w / 2, bottom - w, x + w / 2, bottom, key, 0.9, 2, 0]


def scene(path, motion, paint=()):
    times = [round(i / 10, 1) for i in range(100)]
    tracks = [(t, [path(t)]) for t in times]
    lines = {7: [(t, [[p, 0, 0.1, 0, 1, 1]]) for t, p in paint]}
    return Scene(tracks, [(t, motion(t)) for t in times[1:]], lines, 1920)


def item(kind, start=5.0, end=5.5, vehicle="V7.1", **extra):
    base = {"kind": kind, "start": start, "end": end, "status": "manual"}
    return {**base, "vehicle_id": vehicle, "detector": "cars", **extra}


def aside(entry, place):
    triage.judge([entry], place, VEHICLES)
    return entry.get("aside")


def ahead(t, start=60, speed=0, side=0.5):
    """A vehicle `start` meters ahead that comes closer at `speed` m/s."""
    return box(side, 1.8 * 0.65 / (start - speed * t))


driving, stopped = lambda t: 0.15, lambda t: 0.0


def test_passing_a_parked_vehicle():
    parked = lambda t: ahead(t, start=100, speed=10, side=0.7)
    for kind in ("Double white straddling", "Right turn review", "lane_change"):
        assert aside(item(kind), scene(parked, driving)) == PASSED
    # The same approach while the camera car waits is the other vehicle moving.
    assert aside(item("Double white straddling"), scene(parked, stopped)) is None
    # Ordinary traffic that the camera car slowly catches up with.
    slower = lambda t: ahead(t, start=60, speed=4)
    assert aside(item("Double white straddling"), scene(slower, driving)) is None
    # These checks do not depend on the vehicle's place on the road alone.
    for kind in (
        "Pedestrian clearance",
        "wrong_side",
        "Unmeasured crosswalk proximity",
    ):
        assert aside(item(kind), scene(parked, driving)) is None


def test_waiting_at_a_light():
    def still(t):
        # One misplaced box in the middle of the wait.
        return box(0.8 if t == 5.2 else 0.5 + 0.001 * (round(t * 10) % 2), 0.25)

    entry = item("Double white straddling", 1, 9)
    assert aside(entry, scene(still, stopped)) == STANDING
    assert aside(item("Double white straddling", 1, 9), scene(still, driving)) is None
    # The other vehicle creeps across the line while the camera car waits.
    creeps = lambda t: box(0.5 + 0.02 * t, 0.25)
    entry = item("Double white straddling", 1, 9)
    assert aside(entry, scene(creeps, stopped)) is None


def test_missing_evidence_keeps_the_entry():
    parked = lambda t: ahead(t, start=100, speed=10)
    empty = Scene([], [], {}, 1920)
    assert aside(item("Double white straddling"), empty) is None
    short = Scene([(5.0, [parked(5)])], [(5.0, 0.15)], {}, 1920)
    assert aside(item("Double white straddling"), short) is None
    # Without a matched vehicle, the detector's own boxes locate the track.
    loose = item("Double white straddling", vehicle=None)
    loose["_samples"] = [(5.2, parked(5.2)[:4])]
    assert aside(loose, scene(parked, driving)) == PASSED
    loose = item("Double white straddling", vehicle=None)
    loose["_samples"] = [(5.2, [0, 0, 50, 50])]
    assert aside(loose, scene(parked, driving)) is None


def test_lane_change_needs_a_line_under_the_vehicle():
    steady = lambda t: ahead(t, start=20)
    crossing = [(t, 6.2 - t) for t in np.arange(4.5, 7, 0.1)]
    beside = [(t, 0.9) for t, _ in crossing]
    assert aside(item("lane_change"), scene(steady, driving, crossing)) == LANE
    assert aside(item("lane_change"), scene(steady, driving, beside)) == NO_LINE
    assert aside(item("lane_change"), scene(steady, driving, crossing[:2])) == NO_LINE
    assert aside(item("lane_change", 1, 2), scene(steady, driving, crossing)) == NO_LINE


def test_turns_and_signals_need_support():
    place = scene(lambda t: ahead(t, start=20), driving)
    assert aside(item("Right turn review", marked=False), place) == NO_MARK
    assert aside(item("Right turn review", marked=True), place) is None
    flash = item("Amber flashes", status="observation")
    assert aside(flash, place) == SIGNAL
    turn, flash = item("Right turn review", marked=True), item("Amber flashes")
    triage.judge([flash, turn], place, VEHICLES)
    assert "aside" not in flash
    turn, flash = item("Right turn review", marked=False), item("Amber flashes")
    triage.judge([flash, turn], place, VEHICLES)
    assert flash["aside"] == SIGNAL


def test_plain_lane_changes_have_their_own_list():
    crossing = [(t, 6.2 - t) for t in np.arange(4.5, 7, 0.1)]
    place = scene(lambda t: ahead(t, start=20), driving, crossing)

    def judged(*others, **extra):
        items = [item("lane_change", **extra), *others]
        triage.judge(items, place, VEHICLES | {"V8.1": {"shared_track": 8}})
        return [z.get("aside") for z in items]

    # Flashes go along, but they never bring a lane change back.
    assert judged(item("Amber flashes")) == [LANE, LANE]
    assert judged(item("Amber flashes", vehicle="V8.1")) == [LANE, SIGNAL]
    # Another check flagged the same vehicle at about the same time.
    for kind in ("Lane crossing and signal check", "Double white straddling"):
        assert judged(item(kind, 6.9, 7.2)) == [None, None]
        assert judged(item(kind, 7.1, 7.2)) == [LANE, None]
        assert judged(item(kind, 5, 5.5, vehicle="V8.1")) == [LANE, None]
    assert judged(item("wrong_side"), item("Amber flashes")) == [None] * 3
    # A finding that was itself set aside does not count.
    assert judged(item("Right turn review", marked=False)) == [LANE, NO_MARK]
    # Two entries without a vehicle are not known to be the same one.
    loose = {"vehicle": None, "_samples": [(5.2, ahead(5.2, start=20)[:4])]}
    other = item("Double white straddling", **loose)
    assert judged(other, **loose) == [LANE, None]


def test_repeats_become_one_episode():
    kind = "Double white straddling"
    items = [
        item(kind, 1, 1.2),
        item(kind, 1.4, 1.5, vehicle="V8.1"),
        item(kind, 2.0, 2.1),
        item(kind, 2.2, 2.3, aside=STANDING),
        item(kind, 6.0, 6.1),
    ]
    groups = triage.episodes(items)
    assert [g["items"] for g in groups] == [[0, 2], [1], [3], [4]]
    assert (groups[0]["start"], groups[0]["end"]) == (1, 2.1)
    # Without a vehicle, only repeats in the same place join.
    near, far = [0, 0, 100, 100], [500, 0, 600, 100]
    loose = [
        item(kind, t, t, vehicle=None, _samples=[(t, place)])
        for t, place in [(1, near), (1.5, far), (2, near)]
    ]
    assert [g["items"] for g in triage.episodes(loose)] == [[0, 2], [1]]


def test_regression_fails_when_an_expected_event_is_set_aside():
    rule = {"kind": "lane_change", "start": 5, "end": 6}
    case = {"expected": [rule]}
    found = item("lane_change")
    assert compare(case, [found])["status"] == "PASS"
    result = compare(case, [{**found, "aside": NO_LINE}])
    assert result["status"] == "FAIL" and result["missed"] == [rule]
    assert not result["unreviewed"]


def test_report_sections(tmp_path, monkeypatch):
    from dashcam import summary

    src = tmp_path / "drive.mp4"
    src.write_bytes(b"recording")
    parked = lambda t: ahead(t, start=100, speed=10)
    times = [round(i / 10, 1) for i in range(100)]
    rows = [json.dumps([t, [parked(t), box(0.2, 0.1, key=8)]]) for t in times]
    (tmp_path / "tracks.jsonl").write_text("\n".join(rows) + "\n")
    (tmp_path / "manifest.json").write_text(
        json.dumps([{"width": 1920, "height": 1080}])
    )
    events = [
        {
            "kind": kind,
            "start": a,
            "end": a + 0.4,
            "track": track,
            "detector": "cars",
            "evidence": "x.png",
            "status": "manual",
            "detail": detail,
            "marked": True,
        }
        for kind, a, track, detail in [
            ("Right turn review", 5.0, 7, "parked"),
            ("Lane crossing and signal check", 6.0, 8, "first"),
            ("Lane crossing and signal check", 6.8, 8, "second"),
            ("lane_change", 9.0, 8, "ordinary"),
        ]
    ]
    digest = summary.checksum(src)
    run = tmp_path / "straddle"
    run.mkdir()
    # Two single frames on the parked vehicle, too short to match it to a report.
    seen = [{"time_s": t, "box": parked(t)[:4]} for t in (3.0, 3.4)]
    found = [
        {"start_s": z["time_s"], "end_s": z["time_s"], "observation_indices": [i]}
        for i, z in enumerate(seen)
    ]
    found = [{**z, "image": "sample.png"} for z in found]
    data = {"sha256": digest, "observations": seen, "candidates": found}
    (run / "straddle.json").write_text(json.dumps(data))
    items = summary.build(
        src,
        tmp_path,
        straddle=run,
        unified={
            "source_sha256": digest,
            "events": events,
            "reports": ["x.md"],
            "plates": {},
            "coverage": [],
            "motion": [(t, 0.15) for t in times],
            "paint": {8: [(t, [[0.1, 0, 0.1, 0, 1, 1]]) for t in times]},
        },
    )
    assert [z.get("vehicle_id") is None for z in items[:2]] == [True, True]
    assert [z.get("aside") for z in items] == [PASSED] * 3 + [None, None, LANE]
    text = (tmp_path / "report.md").read_text()
    review, rest = text.split("## Set aside")
    review, changes = review.split("## Lane changes")
    assert "ordinary" in changes and "ordinary" not in review and LANE not in rest
    assert "first · 2 entries" in review and "parked" not in review
    assert PASSED in rest and "parked" in rest.split("## Coverage")[0]
    # The full timeline still lists every entry.
    assert all(z["detail"] in rest.split("## Timeline")[1] for z in items)
    data = json.loads((tmp_path / "summary.json").read_text())
    assert [g["items"] for g in data["episodes"]] == [[0, 1], [2], [3, 4], [5]]
    assert all("_samples" not in z for z in data["items"])
