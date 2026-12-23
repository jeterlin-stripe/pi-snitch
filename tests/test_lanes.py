import json

import cv2 as cv
import numpy as np
import pytest

from dashcam.lane_preview import overlay, run
from dashcam.lanes import LaneMap
from dashcam.media import frames
from dashcam.model import checksum

WHITE = (238, 238, 238)
YELLOW = (10, 205, 234)


def road(*marks):
    frame = np.full((540, 960, 3), 45, np.uint8)
    for x, color, dashed in marks:

        def point(y, x=x):
            return (round(480 + (x - 480) * (y - 250) / 250), y)

        for a, b in [(270, 297), (323, 365), (410, 490)] if dashed else [(270, 502)]:
            cv.line(frame, point(a), point(b), color, 7)
    return frame


def repeat(frame, tracks=()):
    model = LaneMap()
    first = model.update(0, frame, tracks)
    assert not first["lanes"]
    assert all(b["relation_hint"] == "unknown" for b in first["boundaries"])
    return model.update(0.1, frame, tracks)


@pytest.mark.parametrize(
    "color,dashes,hint",
    [
        (WHITE, [False], "unknown"),
        (WHITE, [True], "same_direction"),
        (YELLOW, [True], "opposing"),
        (YELLOW, [False, False], "opposing"),
        (WHITE, [False, False], "same_direction"),
        (WHITE, [True, False], "same_direction"),
    ],
)
def test_paint_and_pair_order(color, dashes, hint):
    row = repeat(road(*[(300 + i * 30, color, d) for i, d in enumerate(dashes)]))
    (mark,) = row["boundaries"]
    assert mark["confirmed"] and mark["color"] == (
        "white" if color == WHITE else "yellow"
    )
    assert mark["relation_hint"] == hint
    assert [s["pattern"] for s in mark["stripes"]] == [
        "dashed" if d else "solid" for d in dashes
    ]
    assert not row["lanes"]


def test_nearby_cars_and_unassigned():
    frame = road((100, WHITE, False), (480, WHITE, True), (870, WHITE, False))
    tracks = [
        [300, 355, 370, 440, 5, 0.9, 2],
        [615, 355, 680, 440, 6, 0.9, 2],
        [35, 300, 65, 350, 7, 0.9, 2],
    ]
    row = repeat(frame, tracks)
    assert row["vehicle_lanes"] == {"5": "1-2", "6": "2-3", "7": None}
    view = overlay(frame, row, tracks)
    assert tuple(view[440, 335]) == (65, 245, 110)
    assert tuple(frame[440, 335]) == (45, 45, 45)


def test_hidden_paint_and_missing_frames():
    frame = road((480, WHITE, False))
    tracks = [[430, 350, 530, 410, 1, 0.9, 2]]
    model = LaneMap()
    model.update(0, frame)
    (mark,) = model.update(0.1, frame, tracks)["boundaries"]
    assert mark["stripes"][0]["pattern"] == "unknown"
    assert mark["confirmed"] and not mark["pattern_repeated"]
    assert not model.update(0.2, road())["boundaries"]
    assert model.update(0.3, frame)["boundaries"][0]["id"] == mark["id"]
    (reset,) = model.update(0.7, frame)["boundaries"]
    assert not reset["confirmed"] and reset["id"] != mark["id"]


def test_crosswalk_and_color_cast():
    frame = road()
    for y in range(285, 500, 40):
        cv.rectangle(frame, (100, y), (860, y + 17), WHITE, -1)
    assert not repeat(frame)["boundaries"]
    tinted = cv.add(road((550, (205, 205, 205), False)), (64.0, 0.0, -35.0, 0.0))
    assert repeat(tinted)["boundaries"][0]["color"] == "white"


def test_preview_track_alignment(tmp_path):
    src = tmp_path / "road.mp4"
    video = cv.VideoWriter(str(src), cv.VideoWriter_fourcc(*"mp4v"), 20, (960, 540))
    for _ in range(10):
        video.write(road((100, WHITE, False), (870, WHITE, False)))
    video.release()
    out = tmp_path / "result"
    summary = tmp_path / "summary.json"
    summary.write_text('{"source_sha256":"wrong"}')
    with pytest.raises(ValueError, match="different recording"):
        run(src, out, tmp_path)
    summary.write_text(json.dumps({"source_sha256": checksum(src)}))
    cache = tmp_path / "tracks.jsonl"
    cache.write_text("[1, []]\n")
    with pytest.raises(ValueError, match="timestamps"):
        run(src, tmp_path / "shifted", tmp_path)
    stamps = [t for t, _, _ in frames(src, 10)]
    cache.write_text("".join(json.dumps([t, []]) + "\n" for t in stamps))
    run(src, out, tmp_path)
    assert [
        json.loads(line)["time_s"]
        for line in (out / "lanes.jsonl").read_text().splitlines()
    ] == stamps
    assert json.loads((out / "coverage.json").read_text())["frames"]["lanes"] == 4
    with pytest.raises(FileExistsError):
        run(src, out)


def established(frame):
    model = LaneMap()
    model.update(0, frame)
    assert model.update(0.1, frame)["lanes"]
    return model


def test_projected_lane_expires_without_refresh_and_uses_stricter_margin():
    frame = road((100, WHITE, False), (480, WHITE, False))
    model = established(frame)
    tracks = [
        [455, 260, 505, 510, 4, 0.9, 2],
        [285, 360, 345, 440, 5, 0.9, 2],
        [428, 385, 454, 440, 6, 0.9, 2],
    ]
    for t in [0.2, 0.3, 0.4]:
        row = model.update(t, frame, tracks)
        (lane,) = row["lanes"]
        assert lane["estimated"] and lane["missing_ids"] == [2]
        assert lane["age_s"] == pytest.approx(t - 0.1)
        assert [m["id"] for m in row["boundaries"]] == [1]
        assert row["vehicle_lanes"] == {"4": None, "5": "1-2", "6": None}
        assert not np.array_equal(
            overlay(frame, row, tracks)[430, 365], frame[430, 365]
        )
    assert not model.update(0.5, frame, tracks)["lanes"]


def test_missing_divider_does_not_merge_adjacent_lanes():
    frame = road((100, WHITE, False), (480, WHITE, True), (870, WHITE, False))
    model = established(frame)
    hidden = model.update(0.2, frame, [[455, 260, 505, 510, 4, 0.9, 2]])
    assert [l["id"] for l in hidden["lanes"]] == ["1-2", "2-3"]
    assert all(l["estimated"] for l in hidden["lanes"])
    visible = model.update(0.3, frame)
    assert [l["id"] for l in visible["lanes"]] == ["1-2", "2-3"]
    assert not any(l["estimated"] for l in visible["lanes"])


def test_projection_requires_consistent_current_evidence(monkeypatch):
    frame = road((100, WHITE, False), (870, WHITE, False))
    left = road((100, WHITE, False))
    assert not established(frame).update(0.2, road())["lanes"]
    assert not established(frame).update(0.6, left)["lanes"]
    divider = road((100, WHITE, False), (480, WHITE, True))
    assert not established(frame).update(0.2, divider)["lanes"]
    model = established(frame)
    monkeypatch.setattr("dashcam.lanes._shift", lambda a, b: 0.035)
    assert not model.update(0.2, left)["lanes"]
    model = established(frame)
    moved = cv.warpAffine(left, np.float32([[1, 0, 34], [0, 1, 0]]), (960, 540))
    (lane,) = model.update(0.2, moved)["lanes"]
    assert lane["estimated"]
    assert lane["polygon"][3][0] == pytest.approx(0.135, abs=0.01)


@pytest.mark.parametrize("x", [420, 480, 520])
def test_faint_mark_inside_lane_does_not_replace_it(x):
    frame = road((100, WHITE, False), (870, WHITE, False))
    model = established(frame)
    marked = frame.copy()
    a, b = [(round(480 + (x - 480) * (y - 250) / 250), y) for y in (300, 345)]
    cv.line(marked, a, b, WHITE, 1)
    track = [[300, 355, 370, 440, 5, 0.9, 2]]
    for t, view in [(0.2, marked), (0.3, marked), (0.4, frame)]:
        row = model.update(t, view, track)
        assert [(l["id"], l["estimated"]) for l in row["lanes"]] == [("1-2", False)]
        assert row["vehicle_lanes"] == {"5": "1-2"}
