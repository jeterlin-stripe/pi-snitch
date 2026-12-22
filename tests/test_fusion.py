import json

import pytest

from dashcam.fusion import combine, extras, groups
from dashcam.model import checksum
from dashcam.summary import build


def fixture(case):
    rows = []
    samples = []
    for i in range(5):
        x = 300 + 15 * i
        v = 550 - 10 * i
        if case == "stop":
            v = 480
        if case == "behind":
            v = 100 + 10 * i
        if case == "far":
            v = x + 300
        if case == "waiting":
            x = 300
        if case == "off-road":
            x = 300 + 15 * i
        p = {
            "kind": 0,
            "box": [x - 15, 100, x + 15, 200],
            "bars": [[a - 15, a + 15, 215] for a in (300, 400, 500, 600)],
            "band": [210, 225],
        }
        if case == "no bars":
            p["bars"] = []
        bottom = 315 if case == "off-road" else 205
        obs = {"1": p, "2": {"kind": 2, "box": [v, 100, v + 100, bottom]}}
        rows.append([i / 10, obs])
        samples.append(
            {"time_s": i / 10, "pairs": [] if case == "separate" else [["1", "2"]]}
        )
    return {"detections": rows, "source_sha256": "a", "candidates": []}, {
        "observations": samples,
        "source_sha256": "a",
    }


@pytest.mark.parametrize(
    "case", ["stop", "behind", "far", "waiting", "off-road", "no bars", "separate"]
)
def test_no_promotions(case):
    data, masks = fixture(case)
    assert not groups(combine(data, masks))


def test_group_and_distance():
    data, masks = fixture("passing")
    assert 0.3 in extras(data["detections"])
    (event,) = groups(combine(data, masks))
    assert len(event) == 5
    assert event[-1]["intervals"] == pytest.approx(1.5)
    data["candidates"] = [
        {
            "before_s": 0.4,
            "person_before": "1",
            "vehicle": "2",
            "measurements": [{"time_s": 0.4, "intervals": 1.5}],
        }
    ]
    masks["observations"] = masks["observations"][-1:]
    (check,) = combine(data, masks)
    assert check["status"] == "supported"


def test_mismatch():
    data, masks = fixture("passing")
    masks["source_sha256"] = "b"
    with pytest.raises(ValueError):
        combine(data, masks)


def test_summary_unmeasurable(tmp_path):
    data, masks = fixture("no bars")
    src = tmp_path / "example.mp4"
    src.write_bytes(b"example")
    for blob, name in [(data, "review"), (masks, "regions")]:
        blob["source_sha256"] = checksum(src)
        (tmp_path / (name + ".json")).write_text(json.dumps(blob))
    (item,) = build(src, tmp_path / "out", pedestrian=tmp_path, regions=tmp_path)
    assert item["status"] == "manual"
    assert "No reliable stripe spacing" in item["detail"]


def test_zoom_does_not_turn_stationary_vehicle_into_alert():
    data, masks = fixture("passing")
    for index, (_, obs) in enumerate(data["detections"]):
        pitch = 100 + 10 * index
        base = 300 - 22 * index
        x = base + index * 0.15 * pitch
        obs["1"]["box"] = [x - 15, 100, x + 15, 200]
        obs["1"]["bars"] = [
            [base + i * pitch - 15, base + i * pitch + 15, 215] for i in range(4)
        ]
        obs["2"]["box"] = [base + 2 * pitch, 100, base + 3 * pitch, 205]
    checks = combine(data, masks)
    assert checks and all(c["status"] == "excluded" for c in checks)


def test_interval_before_and_after_gap():
    data, masks = fixture("passing")
    checks = combine(data, masks)
    separated = checks + [dict(checks[-1], time_s=1.2)]
    assert len(groups(separated)) == 2
    masks["observations"].append({"time_s": 9, "pairs": []})
    with pytest.raises(ValueError, match="timestamp"):
        combine(data, masks)
