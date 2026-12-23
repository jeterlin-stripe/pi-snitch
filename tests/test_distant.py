import json

import pytest

from dashcam.distant import gaps
from dashcam.model import checksum
from dashcam.summary import build


def scene(direction=1):
    rows = []
    for i in range(27):
        px = 300 + direction * 3 * i
        people = [[px - 8, 200, px + 8, 240]] if i <= 2 or i >= 24 else []
        vx = 300 + direction * (60 - 2 * i)
        rows.append((i / 10, people, [[vx - 50, 170, vx + 50, 260]]))
    return rows


@pytest.mark.parametrize("direction", [-1, 1])
def test_long_occlusion_is_only_a_visibility_gap(direction):
    (event,) = gaps(scene(direction))
    assert event["before_s"] == 0.2 and event["after_s"] == 2.4
    assert "best" not in event
    assert set(event["crop_people"]) == {0, 0.1, 0.2, 2.4, 2.5, 2.6}
    assert len(event["crop_vehicle"]) == 25
    assert event["direction"] == direction
    assert event["separating"]
    assert len(event["overlap_samples_s"]) >= 16


@pytest.mark.parametrize(
    "fault",
    ["parked", "interrupted", "visible", "distant", "wrong_direction", "late", "crowd"],
)
def test_unreliable_passages_are_rejected(fault):
    rows = scene()
    if fault == "parked":
        for _, _, cars in rows:
            cars[0] = [290, 170, 390, 260]
    if fault == "interrupted":
        rows[10][2].clear()
    if fault == "visible":
        rows[10][1].append([322, 200, 338, 240])
    if fault == "distant":
        for _, _, cars in rows:
            cars[0][3] = 210
    if fault == "wrong_direction":
        rows[24][1][0], rows[26][1][0] = rows[26][1][0], rows[24][1][0]
    if fault == "late":
        del rows[12]
    if fault == "crowd":
        rows[25][1].append([370, 201, 385, 240])
    assert not gaps(rows)


@pytest.mark.parametrize("direction", [-1, 1])
@pytest.mark.parametrize("case", ["clear", "missing", "overlap", "closing"])
def test_departure_changes_review_status_only_with_visible_separation(
    tmp_path, direction, case
):
    rows = scene(direction)
    if case == "missing":
        rows[-1][2].clear()
    if case in ("overlap", "closing"):
        shift = direction * (15 if case == "overlap" else 8)
        car = rows[-1][2][0]
        car[0] += shift
        car[2] += shift
    (event,) = gaps(rows)
    assert event["separating"] == (case == "clear")
    video = tmp_path / "synthetic.mp4"
    video.write_bytes(b"fixture")
    run = tmp_path / "pedestrian"
    run.mkdir()
    (run / "review.json").write_text(
        json.dumps({"source_sha256": checksum(video), "candidates": [event]})
    )
    (item,) = build(video, tmp_path / "summary", pedestrian=run)
    assert item["kind"] == "Pedestrian visibility gap"
    assert item["status"] == ("observation" if case == "clear" else "manual")
    travel = "left to right" if direction == 1 else "right to left"
    assert travel in item["detail"]
    assert item["kind"] in (tmp_path / "summary" / "report.md").read_text()
