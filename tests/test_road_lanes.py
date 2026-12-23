import json

import cv2 as cv
import numpy as np
import pytest

from dashcam import lane_preview, road_model
from dashcam.lanes import H, _paint
from dashcam.media import frames
from dashcam.model import checksum
from dashcam.road_lanes import Line, RoadLanes, measure, pattern
from dashcam.road_model import AHEAD, Camera, RoadModel, calibrate, travel_direction

WHITE = (238, 238, 238)
YELLOW = (10, 205, 234)
DOWN = 1.3
CAMERA = Camera(0.49, 0.58, 960, 540)


def draw(frame, side, color=WHITE, t=0.0, dashed=False, speed=15, worn=()):
    """Paint a 15 cm stripe on a flat road, `side` meters right of the camera."""
    pieces = [(3.0, 60.0)]
    if dashed:
        first = -(speed * t) % 10
        pieces = [(z, z + 4) for z in np.arange(first - 10, 60, 10)]
    for near, far in pieces:
        near = max(near, 3.0)
        if far <= near:
            continue
        z = np.array([near, near, far, far])
        x = side + np.array([-0.075, 0.075, 0.075, -0.075])
        u, v = CAMERA.project(x, DOWN, z)
        shape = np.stack([u * 960, v * 540], axis=1)
        cv.fillPoly(frame, [np.rint(shape).astype(np.int32)], color)
    for a, b in worn:
        frame[a:b] = 60
    return frame


def road(*stripes, t=0.0, **kwargs):
    frame = np.full((540, 960, 3), 60, np.uint8)
    for side, color, dashed in stripes:
        draw(frame, side, color, t, dashed, **kwargs)
    return frame


def estimate(sides=(-5.2, -1.7, 1.7, 5.2), prob=(0.1, 0.9, 0.9, 0.1), speed=15):
    lines = np.zeros((4, 33, 2))
    lines[..., 0] = np.array(sides)[:, None]
    lines[..., 1] = DOWN
    return {
        "lines": lines,
        "spread": np.full((4, 33), 0.1),
        "prob": np.array(prob),
        "motion": np.array([speed, 0, 0, 0, 0, 0.0]),
    }


def play(scene, count=12, tracks=(), **kwargs):
    lanes = RoadLanes(CAMERA)
    for i in range(count):
        row = lanes.update(i / 10, scene(i / 10), estimate(**kwargs), tracks, AHEAD)
    return row


def test_camera_projects_and_warps():
    x, y = CAMERA.project(0, 0, 1000)
    assert (x, y) == (pytest.approx(0.49), pytest.approx(0.58))
    left, low = CAMERA.project(-1.7, DOWN, 10)
    right, _ = CAMERA.project(1.7, DOWN, 10)
    assert left < 0.49 < right and low > 0.58
    # A small mark straight ahead lands on the model's own vanishing point.
    frame = np.zeros((540, 960, 3), np.uint8)
    cv.circle(frame, (round(0.49 * 960), round(0.58 * 540)), 3, (255, 255, 255), -1)
    narrow, wide = CAMERA.inputs(frame)
    assert narrow.shape == (6, 128, 256) and narrow.dtype == np.uint8
    for view, (cx, cy) in [(narrow, (256, 47.6)), (wide, (256, 151.8))]:
        rows, cols = np.nonzero(view[0] > 100)
        assert 2 * cols.mean() == pytest.approx(cx, abs=2)
        assert 2 * rows.mean() == pytest.approx(cy, abs=2)


@pytest.mark.parametrize(
    "right,color,stripes,hint",
    [
        ([(1.7, WHITE, False)], "white", ["solid"], "unknown"),
        ([(1.7, WHITE, True)], "white", ["dashed"], "same_direction"),
        ([(1.7, YELLOW, True)], "yellow", ["dashed"], "opposing"),
        (
            [(1.58, YELLOW, False), (1.82, YELLOW, False)],
            "yellow",
            ["solid", "solid"],
            "opposing",
        ),
        ([(1.58, WHITE, False), (1.82, WHITE, False)], "white", ["solid"] * 2, None),
    ],
)
def test_paint_beside_a_model_line(right, color, stripes, hint):
    row = play(lambda t: road((-1.7, WHITE, False), *right, t=t))
    line = next(z for z in row["lines"] if z["name"] == "right")
    assert (line["color"], line["stripes"]) == (color, stripes)
    if hint:
        assert line["relation_hint"] == hint
    assert [lane["id"] for lane in row["lanes"]] == ["own lane"]
    assert row["lanes"][0]["width_m"] == pytest.approx(3.4, abs=0.01)


def test_uncertain_paint_is_never_called_dashed():
    # Worn away on fixed rows, so the gaps do not slide toward the camera.
    gaps = [(a, a + 12) for a in range(330, 540, 24)]
    row = play(lambda t: road((1.7, WHITE, False), worn=gaps))
    assert row["lines"][1]["stripes"] == ["unknown"]
    # A stationary camera cannot tell dashes from worn paint.
    row = play(lambda t: road((1.7, WHITE, True), t=0), speed=0)
    assert row["lines"][1]["stripes"] == ["unknown"]
    # A line inferred by the model without paint has no color.
    row = play(lambda t: road())
    assert all(z["color"] is None and not z["stripes"] for z in row["lines"])
    # Too few readings.
    row = play(lambda t: road((1.7, WHITE, False)), count=4)
    assert row["lines"][1]["color"] is None


def test_dashes_need_a_moving_camera():
    # Ten samples of 40% cover that slides down the rows.
    rows = np.arange(330, 500)
    covers = np.zeros((10, 2, H), bool)
    covers[:, 1, rows] = True
    for i in range(10):
        covers[i, 0, rows] = (rows + 10 * i) % 100 < 40
    assert pattern(covers, True) == "dashed"
    assert pattern(covers, False) == "unknown"


def test_paint_beside_the_line_is_ignored():
    guess = estimate()
    line = Line(CAMERA, guess["lines"][2], guess["spread"][2], AHEAD)
    paint = list(
        _paint(road((1.7, WHITE, False)), (), round(0.61 * H), round(0.94 * H))
    )
    assert measure(line, paint)[0] == "white"
    assert measure(line, paint, 1.0) is None and measure(line, paint, -1.0) is None


def test_doubtful_lines_and_widths_make_no_lane():
    scene = road((-1.7, WHITE, False), (1.7, WHITE, False))
    assert not play(lambda t: scene, prob=(0.1, 0.9, 0.4, 0.1))["lanes"]
    assert not play(lambda t: scene, sides=(-9, -4, 4, 9))["lanes"]
    lanes = RoadLanes(CAMERA)
    unsure = estimate()
    unsure["spread"][2] = 0.8
    row = lanes.update(0, scene, unsure, (), AHEAD)
    assert not row["lanes"] and [z["name"] for z in row["lines"]] == ["left"]


def box(side, ahead, label, kind=2):
    (l, r), (b, _) = CAMERA.project(np.array([side - 0.9, side + 0.9]), DOWN, ahead)
    return [l * 960, b * 540 - 60, r * 960, b * 540, label, 0.9, kind]


def test_vehicles_are_placed_in_lanes():
    scene = road((-1.7, WHITE, False), (1.7, WHITE, True))
    tracks = [
        box(0, 12, 1),
        box(3.4, 14, 2),
        box(1.7, 12, 3),
        box(9, 12, 4),
        box(0, 20, 5, kind=3),
    ]
    row = play(lambda t: scene, tracks=tracks, prob=(0.1, 0.9, 0.9, 0.9))
    assert row["vehicle_lanes"] == {
        "1": "own lane",
        "2": "right lane",
        "3": None,
        "4": None,
    }


def test_votes_reset_after_a_lane_change():
    lanes = RoadLanes(CAMERA)
    scene = road((1.7, YELLOW, False))
    for i in range(12):
        row = lanes.update(i / 10, scene, estimate(), (), AHEAD)
    assert row["lines"][1]["color"] == "yellow"
    # The model's right line jumps to the next marking.
    moved = estimate(sides=(-5.2, -1.7, 3.4, 5.2))
    row = lanes.update(1.2, scene, moved, (), AHEAD)
    assert row["lines"][1]["color"] is None


def motion(camera, x, y, count=60, speed=10.0, yaw=0.0):
    """Velocities that point at (x, y) in the image."""
    p = np.array([x * camera.size[0], y * camera.size[1], 1.0])
    right, down, ahead = np.linalg.inv(camera.matrix) @ p
    return [[speed, speed * right / ahead, speed * down / ahead, 0, 0, yaw]] * count


def test_travel_direction_needs_steady_driving():
    found = travel_direction(CAMERA, motion(CAMERA, 0.47, 0.61))
    assert found == (pytest.approx(0.47), pytest.approx(0.61))
    assert travel_direction(CAMERA, []) is None
    assert travel_direction(CAMERA, motion(CAMERA, 0.47, 0.61, count=20)) is None
    assert travel_direction(CAMERA, motion(CAMERA, 0.47, 0.61, speed=2)) is None
    assert travel_direction(CAMERA, motion(CAMERA, 0.47, 0.61, yaw=0.2)) is None
    mixed = motion(CAMERA, 0.4, 0.6) + motion(CAMERA, 0.6, 0.6)
    assert travel_direction(CAMERA, mixed) is None


class Fake:
    """Drives toward a fixed point in the image, whatever the camera assumes."""

    aim = (0.49, 0.58)
    speed = 10.0

    def reset(self):
        self.resets = getattr(self, "resets", 0) + 1

    def update(self, t, frame, camera):
        guess = estimate()
        guess["motion"] = np.array(motion(camera, *self.aim, 1, self.speed)[0])
        return guess


def clip(path, seconds=4, fps=30):
    video = cv.VideoWriter(str(path), cv.VideoWriter_fourcc(*"mp4v"), fps, (960, 540))
    for i in range(seconds * fps):
        video.write(road((-1.7, WHITE, False), (1.7, WHITE, True), t=i / fps))
    video.release()


def test_calibration_settles_or_gives_up(tmp_path):
    src = tmp_path / "road.mp4"
    clip(src)
    model = Fake()
    assert calibrate(src, model) == (pytest.approx(0.49), pytest.approx(0.58))
    assert model.resets == 2
    model.speed = 1.0
    assert calibrate(src, model) is None
    model.speed, model.aim = 10.0, (0.49, 0.95)
    assert calibrate(src, model) is None


def test_model_preview(tmp_path, monkeypatch):
    src = tmp_path / "road.mp4"
    clip(src)
    monkeypatch.setattr(road_model, "RoadModel", Fake)
    stamps = [t for t, _, _ in frames(src, 10)]
    analysis = tmp_path / "analysis"
    analysis.mkdir()
    (analysis / "summary.json").write_text(json.dumps({"source_sha256": checksum(src)}))
    cache = analysis / "tracks.jsonl"
    cache.write_text("".join(json.dumps([t, [box(0, 12, 1)]]) + "\n" for t in stamps))
    out = tmp_path / "out"
    lane_preview.run(src, out, analysis, "model")
    rows = [json.loads(line) for line in (out / "lanes.jsonl").read_text().splitlines()]
    assert [row["time_s"] for row in rows] == stamps
    assert rows[-1]["vehicle_lanes"] == {"1": "own lane"}
    assert [z["stripes"] for z in rows[-1]["lines"]] == [["solid"], ["dashed"]]
    coverage = json.loads((out / "coverage.json").read_text())
    assert coverage["frames"]["own_lane"] == coverage["frames"]["samples"] == 40
    assert (out / "preview.mp4").is_file()
    cache.write_text("[9, []]\n")
    with pytest.raises(ValueError, match="timestamps"):
        lane_preview.run(src, tmp_path / "shifted", analysis, "model")
    monkeypatch.setattr(Fake, "speed", 1.0)
    lane_preview.run(src, tmp_path / "slow", None, "model")
    assert "Lane detection was off" in (tmp_path / "slow" / "report.md").read_text()
    assert not (tmp_path / "slow" / "preview.mp4").exists()


def test_missing_or_changed_model(tmp_path, monkeypatch):
    path = tmp_path / "model.onnx"
    monkeypatch.setattr(road_model, "WEIGHTS", path)
    with pytest.raises(ValueError, match="Install the optional lane model"):
        RoadModel()
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="checksum"):
        RoadModel()


@pytest.mark.skipif(not road_model.WEIGHTS.is_file(), reason="Optional model absent")
def test_real_model_runs():
    pytest.importorskip("onnxruntime")
    model = RoadModel()
    frame = road((-1.7, WHITE, False), (1.7, WHITE, False))
    first = model.update(0, frame, CAMERA)
    assert first["lines"].shape == (4, 33, 2) and np.isfinite(first["lines"]).all()
    assert ((first["prob"] >= 0) & (first["prob"] <= 1)).all()
    model.update(0.05, frame, CAMERA)
    # A gap in time clears the model's memory.
    again = model.update(5, frame, CAMERA)
    assert np.allclose(first["lines"], again["lines"])
