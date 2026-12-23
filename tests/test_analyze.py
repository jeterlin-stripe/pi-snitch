import json
from pathlib import Path
from types import SimpleNamespace

import cv2 as cv
import numpy as np
import pytest
import yaml

from dashcam import analyze, pedestrian, replay, wheel_review
from dashcam.model import checksum
from dashcam.summary import build


class NoDetections:
    def __init__(self, cfg):
        self.net = self
        self.calls = 0

    def reset(self):
        pass

    def detect(self, frame):
        self.calls += 1
        return SimpleNamespace(xyxy=[], conf=[], cls=[])

    def predict(self, frame, **kwargs):
        self.calls += 1
        return [SimpleNamespace(boxes=self)]

    def cpu(self):
        return self

    def numpy(self):
        return self

    def track(self, boxes):
        return np.empty((0, 8))


@pytest.mark.parametrize(("masks", "lanes"), [(False, None), (True, "paint")])
def test_unified_generated_video(tmp_path, monkeypatch, masks, lanes):
    if masks:

        class MaskModel:
            def predict(self, frame):
                return np.zeros((2, 96, 168))

        monkeypatch.setattr("dashcam.segment.Mapillary", MaskModel)
    src = tmp_path / "blank road.mp4"
    video = cv.VideoWriter(str(src), cv.VideoWriter_fourcc(*"mp4v"), 20, (640, 360))
    for _ in range(20):
        video.write(np.zeros((360, 640, 3), dtype=np.uint8))
    video.release()
    out = tmp_path / "review"
    models = []
    for module in (replay, pedestrian, wheel_review):
        model = NoDetections({})
        models.append(model)
        monkeypatch.setattr(module, "Detector", lambda cfg, m=model: m)
    baseline = Path("configs/baseline.yaml")
    saved = baseline.read_bytes()
    assert (
        analyze.analyze_recording(src, out, ocr=False, masks=masks, lanes=lanes) == []
    )
    assert [m.calls for m in models] == [10, 10, 20]
    assert baseline.read_bytes() == saved
    assert yaml.safe_load((out / "config.yaml").read_text())["event"]["lane_changes"]
    result = json.loads((out / "summary.json").read_text())
    assert result["source_sha256"] == checksum(src)
    assert len(result["reports"]) == 4 + int(masks) + bool(lanes)
    assert ("lanes/report.md" in result["reports"]) == bool(lanes)
    assert all((out / link).exists() for link in result["reports"])
    assert len((out / "tracks.jsonl").read_text().splitlines()) == 10
    assert "No review events found" in (out / "report.md").read_text()
    with pytest.raises(FileExistsError):
        analyze.analyze_recording(src, out)


def test_require_local_file(tmp_path):
    dest = tmp_path / "dest"
    with pytest.raises(ValueError):
        analyze.analyze_recording(tmp_path, dest)
    assert not dest.exists()


def test_timeline_order_and_status(tmp_path):
    src = tmp_path / "test.mp4"
    src.write_bytes(b"test")
    out = tmp_path / "review"
    lines = out / "lines"
    lines.mkdir(parents=True)
    digest = checksum(src)
    vid = digest[:20]
    (lines / "manifest.json").write_text(json.dumps([{"video_id": vid, "offset": 0}]))
    (lines / "centerline-review.json").write_text("[]")
    (lines / "events.jsonl").write_text(
        json.dumps(
            {"video_id": vid, "uncertain": True, "crossing_s": 4, "settled_s": 5}
        )
    )
    data = {
        "source_sha256": digest,
        "reports": [],
        "events": [
            {
                "start": 1,
                "end": 2,
                "kind": "signal",
                "status": "observation",
                "detail": "amber",
                "evidence": "signal.mp4",
            }
        ],
        "coverage": ["test"],
        "plates": {
            "2": {"candidate": None, "votes": {}, "angled_votes": {"ABC-0123": 1}}
        },
    }
    result = build(src, out, lines=lines, unified=data)
    assert [i["status"] for i in result] == ["observation", "manual"]
    assert "unresolved" in (out / "report.md").read_text()
    data["source_sha256"] = "wrong"
    with pytest.raises(ValueError, match="changed"):
        build(src, out, lines=lines, unified=data)


def test_track_ocr_isolation(monkeypatch):
    monkeypatch.setattr(analyze, "read_rear", lambda car: ["ABC0123"])
    frame = np.zeros((320, 640, 3), np.uint8)
    cars = analyze.Cars(True)
    cars.observe(
        0, frame, [[10, 20, 210, 150, 2, 0.8, 2, 0], [240, 20, 440, 150, 3, 0.8, 0, 1]]
    )
    assert dict(cars.readings) == {2: [(0, "ABC0123")]}
    private = analyze.Cars(False)
    private.observe(0, frame, [[10, 20, 210, 150, 2, 0.8, 2, 0]])
    assert not private.readings
