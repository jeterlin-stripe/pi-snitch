import json
import subprocess
from argparse import Namespace
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

from dashcam.evaluate import evaluate, score
from dashcam.label import templates
from dashcam.media import export, groups, inspect, scan, windows
from dashcam.model import Detector
from dashcam.replay import replay
from dashcam.vision import Maneuver, Road

config = Path("configs/baseline.yaml")
cfg = yaml.safe_load(config.read_text())


def drive(values, ego=False):
    state = Maneuver()
    results = []
    for i, d in enumerate(values):
        e = state.step(
            i / 10, d, 0.5 if ego or d is None else 0.5 + d * 0.3, 0, **cfg["event"]
        )
        if e:
            results.append(e)
    return results


def test_crossings():
    events = drive([-0.3] * 6 + [-0.03, 0.03] + [0.3] * 6 + [0.02, -0.02] + [-0.3] * 6)
    assert [e["direction"] for e in events] == ["right", "left"]
    assert events[0]["crossing_s"] == pytest.approx(0.65)
    assert not any(e["uncertain"] for e in events)


@pytest.mark.parametrize(
    "values",
    [
        [-0.2] * 8 + [0.02, -0.03] * 12,
        [-0.2] * 8 + [None] * 6 + [0.2] * 8,
        [-0.2] * 8 + [0.2] * 3 + [-0.2] * 8,
        [0.02, -0.01] * 10,
        [-0.5, -0.4, -0.3] * 12,
    ],
)
def test_no_trigger(values):
    assert not drive(values)


def test_ego_and_occlusion():
    assert drive([-0.3] * 8 + [0.3] * 8, True)[0]["uncertain"]
    assert drive([-0.3] * 8 + [-0.02, None] + [0.3] * 8)[0]["uncertain"]


def test_merge():
    a, b, c = [{"crossing_s": t, "settled_s": t + 0.5} for t in (2, 3, 27)]
    assert windows([b, c, a], 0, 30, 10, 5) == [[0, 8.5, [a, b]], [17, 30, [c]]]
    assert a["truncated"] and c["truncated"]


def test_duplicate():
    l = {
        "drive": "a",
        "direction": "left",
        "crossing_s": 1.0,
        "anchor_x": 0.2,
        "anchor_y": 0.5,
    }
    l["class"] = "car"
    p = dict(l, boxes=[[1, 0, 0.1, 0.4, 0.6]])
    result, fp, fn = score([l], [p, p, dict(p, direction="right")], 1)
    assert result["tp"] == 1 and result["duplicates"] == 1 and len(fp) == 2 and not fn
    assert score([], [], 0)[0]["recall"] is None
    assert score([dict(l, anchor_x=0.8)], [p], 1)[0]["fn"] == 1


def test_missing_weights(tmp_path):
    with pytest.raises(FileNotFoundError):
        Detector(dict(cfg, weights=str(tmp_path / "missing.pt")))


def test_vfr(tmp_path):
    path = tmp_path / "a file.mov"
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=s=320x180:r=30:d=2",
            "-vf",
            "select='if(lt(t,1),1,not(mod(n,2)))'",
            "-fps_mode",
            "vfr",
            "-c:v",
            "libx264",
            str(path),
        ],
        check=True,
    )
    r = scan(path)
    assert r["variable"] and r["frames"] == 45
    a = dict(r, path=str(path), offset=0, drive="d", video_id="a", split="dev")
    b = dict(a, offset=r["duration"], video_id="b")
    with pytest.raises(ValueError):
        groups([a, b], "dev")
    b["verified_continuous"] = True
    assert export(
        groups([a, b], "dev")["d"], 1.5, 2.5, tmp_path / "clip.mp4"
    ) == pytest.approx(1, abs=0.1)


class Fake:
    def reset(self):
        self.i = 0

    def detect(self, frame):
        return frame

    def track(self, frame):
        x = 190 + min(100, max(0, (self.i - 6) * 10))
        self.i += 1
        return [
            [x - 12, 180, x + 12, 270, 1, 0.9, 2, 0],
            [640 - x - 12, 180, 640 - x + 12, 270, 2, 0.9, 3, 1],
        ]


def test_pipeline(tmp_path):
    path = tmp_path / "road.mp4"
    image = np.zeros((360, 640, 3), np.uint8)
    for sign in (-1, 1):
        cv2.line(
            image, (320 + sign * 32, 180), (320 + sign * 130, 340), (255, 255, 255), 5
        )
    lines, _ = Road(**cfg["road"]).update(image)
    assert lines is not None
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (640, 360))
    for _ in range(30):
        writer.write(image)
    writer.release()
    lane_config = tmp_path / "lane.yaml"
    lane_config.write_text(
        yaml.safe_dump(dict(cfg, event=dict(cfg["event"], lane_changes=True)))
    )
    run = tmp_path / "run"
    manifest = tmp_path / "manifest.json"
    inspect(path, manifest)
    replay(
        Namespace(
            config=lane_config,
            manifest=manifest,
            split="dev",
            out=run,
            seconds=None,
            overlay=(0, 1),
        ),
        Fake(),
    )
    events = [json.loads(s) for s in (run / "events.jsonl").read_text().splitlines()]
    assert len(events) == 2 and len(list(run.glob("clip-*"))) == 1
    assert {e["direction"] for e in events} == {"left", "right"}
    labels = tmp_path / "labels"
    templates(labels)
    evaluate(run, labels)
    assert json.loads((run / "evaluation.json").read_text())["status"] == "unreviewed"
    vid = events[0]["video_id"]
    with (labels / "reviewed.csv").open("a") as file:
        file.write(f"{vid},0,3,true\n")
    with (labels / "labels.csv").open("a") as file:
        for e in events:
            at, x, _y, u, v = min(e["boxes"], key=lambda b: abs(b[0] - e["crossing_s"]))
            status = "observable" if e["class"] == "car" else "ambiguous"
            file.write(
                f"{vid},{at},{e['direction']},{e['class']},{(x + u) / 2},{v},{status},\n"
            )
    evaluate(run, labels)
    result = json.loads((run / "evaluation.json").read_text())
    assert result["clean"]["tp"] == 1 and result["excluded_predictions"] == 1


def test_geometry_collapse():
    events = drive([-0.3] * 7 + [-0.03, 0.03] + [None] * 10)
    assert (
        len(events) == 1
        and events[0]["uncertain"]
        and events[0]["reason"] == "lost lane geometry"
    )


def test_shake_curve_merge_and_divider():
    # A moving camera shifts the road and vehicle together.
    state = Maneuver()
    for i in range(60):
        shift = np.sin(i / 8) * 0.09 + (-1) ** i * 0.01
        assert state.step(i / 10, -0.2, 0.45 + shift, 0, **cfg["event"]) is None
    assert not drive([-0.3] * 8 + [-0.07, 0.02] * 20)
    assert not drive([-0.4] * 10 + [None] * 8 + [0.3] * 8)


def test_player_resume(tmp_path, monkeypatch):
    from dashcam.label import label

    path = tmp_path / "empty.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=size=320x180:rate=5:duration=1",
            str(path),
        ],
        check=True,
    )
    manifest = tmp_path / "input.json"
    inspect(path, manifest)
    args = Namespace(manifest=manifest, out=tmp_path / "labels", split="dev")
    for key in ["namedWindow", "destroyAllWindows", "imshow"]:
        monkeypatch.setattr(cv2, key, lambda *args: None)
    clicks = []
    monkeypatch.setattr(cv2, "setMouseCallback", lambda name, cb: clicks.append(cb))
    keys = iter("clruc lvq".replace(" ", ""))

    def wait(ms):
        k = next(keys)
        if k == "c":
            clicks[-1](cv2.EVENT_LBUTTONDOWN, 550, 200, 0, None)
            return -1
        return ord(k)

    monkeypatch.setattr(cv2, "waitKey", wait)
    label(args)
    assert len((args.out / "labels.csv").read_text().splitlines()) == 2
    keys = iter("...v")
    label(args)
    assert len((args.out / "reviewed.csv").read_text().splitlines()) == 3
    assert list(json.loads((args.out / "resume-dev.json").read_text()).values()) == [
        1.0
    ]
