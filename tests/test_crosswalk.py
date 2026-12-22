import json
from pathlib import Path

import numpy as np
import pytest

from dashcam.crosswalk import nearby, pairs, regions, review
from dashcam.model import checksum
from dashcam.segment import MAP_ROOT, Mapillary


def test_class_and_component_filter():
    scores = np.zeros((2, 48, 84))
    scores[0, :, :] = 1
    scores[1, 2:4, 2:6] = 0.99
    scores[1, 8:15, 10:18] = 0.75
    labels = regions(scores)
    assert np.count_nonzero(labels) == 56
    assert nearby(labels, (-1, 10), (480, 840)) == set()


def test_shared_region():
    obs = {
        "a": {"box": [85, 40, 115, 120], "kind": 0},
        "b": {"box": [170, 15, 220, 125], "kind": 2},
    }
    mask = np.zeros((48, 84), int)
    mask[10:16, 8:20] = 1
    assert pairs(mask, obs, (480, 840)) == [("a", "b")]
    mask[:, 14:] = 2
    assert pairs(mask, obs, (480, 840)) == []
    assert pairs(mask, {"a": obs["a"]}, (480, 840)) == []


def test_include_evidence_outside_stride(tmp_path, monkeypatch):
    src = tmp_path / "clip"
    src.write_bytes(b"test")
    rows = [[i / 10, {}] for i in range(6)]
    data = {
        "source_sha256": checksum(src),
        "detections": rows,
        "candidates": [{"best": {"time_s": 0.3}}],
    }
    (tmp_path / "review.json").write_text(json.dumps(data))
    monkeypatch.setattr(
        "dashcam.crosswalk.frames",
        lambda *_: ((t, np.zeros((90, 160, 3), np.uint8), 0.1) for t, _ in rows),
    )

    class Fake:
        def predict(self, frame):
            return np.zeros((2, 96, 168))

    out = tmp_path / "out"
    review(src, tmp_path, out, Fake())
    result = json.loads((out / "regions.json").read_text())
    assert result["samples"] == 3 and result["replay_frames"] == 2
    assert (out / "frame-0.30.png").is_file()


def test_local_mask_at_known_crossing():
    src = Path("data/fixtures/pedestrian.mp4")
    if not src.exists() or not (MAP_ROOT / "model.safetensors").exists():
        pytest.skip("Local model or footage absent")
    pytest.importorskip("transformers")
    from dashcam.media import frames

    stream = frames(src, 10)
    try:
        frame = next(f for t, f, _ in stream if abs(t - 5.8) < 0.001)
    finally:
        stream.close()
    labels = regions(Mapillary().predict(frame))
    assert nearby(labels, (540, 725), frame.shape) & nearby(
        labels, (661, 728), frame.shape
    )
