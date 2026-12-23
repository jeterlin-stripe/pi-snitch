import json
import subprocess
from pathlib import Path

import pytest

from dashcam import regression
from dashcam.model import checksum


def rule(start=1, end=3, **kwargs):
    return {"kind": "crossing", "start": start, "end": end, **kwargs}


def hit(t=2, **kwargs):
    return {**rule(t, t, status="candidate"), "evidence": "frame.png", **kwargs}


def test_overlapping_rules_need_distinct_events():
    case = {"expected": [rule(), rule(1, 1)]}
    result = regression.compare(case, [hit(1), hit(3)])
    assert result["status"] == "PASS"
    assert len(result["matches"]) == 2
    assert len(regression.compare(case, [hit(1)])["missed"]) == 1


def test_wrong_time_or_status_and_unlabeled_events():
    case = {"expected": [rule(status="candidate", contains="right")]}
    result = regression.compare(
        case,
        [
            hit(status="manual", detail="right"),
            hit(4, detail="right"),
            hit(detail="left"),
        ],
    )
    assert result["status"] == "FAIL"
    assert len(result["missed"]) == 1
    assert not result["false_positives"]
    assert len(result["unreviewed"]) == 3
    assert regression.compare(case, [hit(detail="moving right")])["status"] == "PASS"


def test_false_positives_only_in_labeled_scope():
    assert regression.compare({"expected": []}, [])["status"] == "UNSCORED"
    negative = {"expected": [], "forbidden": [rule()]}
    assert regression.compare(negative, [hit(4)])["status"] == "PASS"
    assert regression.compare(negative, [hit()])["false_positives"] == [hit()]
    case = {"expected": [rule()], "exhaustive": ["crossing"]}
    result = regression.compare(case, [hit(), hit(3), hit(kind="signal")])
    assert result["false_positives"] == [hit(3)]
    assert result["unreviewed"] == [hit(kind="signal")]


@pytest.fixture
def manifest(tmp_path):
    video = tmp_path / "example.mp4"
    video.write_bytes(b"fixture")
    case = {
        "name": "road",
        "file": video.name,
        "sha256": checksum(video),
        "expected": [rule()],
    }
    path = tmp_path / "cases.json"
    path.write_text(json.dumps([case]))
    return path


@pytest.mark.parametrize(
    "bad",
    [
        {"name": "../bad"},
        {"file": "/outside"},
        {"expected": [rule(3, 1)]},
        {"sha256": "bad"},
        {"expect": []},
        {"masks": "no"},
    ],
)
def test_invalid_manifest(manifest, bad):
    case = json.loads(manifest.read_text())[0]
    with pytest.raises((ValueError, TypeError)):
        regression.validate([{**case, **bad}])
    with pytest.raises(ValueError):
        regression.validate([case, case])


def test_offline_batch_and_rescore(tmp_path, manifest, monkeypatch):
    case = json.loads(manifest.read_text())[0]
    cases = [
        {**case, "masks": True},
        {**case, "name": "negative", "expected": [], "forbidden": [rule()]},
    ]
    manifest.write_text(json.dumps(cases))
    calls = []

    def analyze(cmd, **kwargs):
        assert cmd[1:4] == ["-m", "dashcam", "analyze"]
        assert "--no-ocr" in cmd and kwargs["check"]
        dest = Path(cmd[cmd.index("--out") + 1])
        assert ("--masks" in cmd) == (dest.name == "road")
        calls.append(dest)
        dest.mkdir()
        (dest / "report.md").touch()
        (dest / "frame.png").touch()
        (dest / "summary.json").write_text(
            json.dumps({"source_sha256": case["sha256"], "items": [hit()]})
        )

    monkeypatch.setattr(subprocess, "run", analyze)
    out = tmp_path / "run"
    assert regression.run(manifest, out, jobs=2) == 1
    assert [r["status"] for r in json.loads((out / "results.json").read_text())] == [
        "PASS",
        "FAIL",
    ]
    assert "road/frame.png" in (out / "report.md").read_text()
    with pytest.raises(FileExistsError):
        regression.run(manifest, out)
    manifest.write_text(json.dumps(cases[:1]))
    assert regression.run(manifest, tmp_path / "again", rescore=out) == 0
    assert len(calls) == 2
    (out / "road/frame.png").unlink()
    assert regression.run(manifest, tmp_path / "no-frame", rescore=out) == 2
    manifest.write_text(json.dumps([case]))
    assert regression.run(manifest, tmp_path / "mismatch", rescore=out) == 2


def test_failed_analyzer_and_changed_video_are_errors(tmp_path, manifest, monkeypatch):
    case = json.loads(manifest.read_text())[0]
    manifest.write_text(
        json.dumps([case, {**case, "name": "changed", "sha256": "0" * 64}])
    )

    def fail(cmd, **kwargs):
        raise subprocess.CalledProcessError(1, cmd)

    monkeypatch.setattr(subprocess, "run", fail)
    out = tmp_path / "run"
    assert regression.run(manifest, out) == 2
    failed, changed = json.loads((out / "results.json").read_text())
    assert "road.log" in failed["error"]
    assert "checksum" in changed["error"]
    assert not (out / "changed.log").exists()


@pytest.mark.parametrize(
    "fault",
    [
        "missing",
        "other",
        "duplicate",
        "omitted",
        "path",
        "orphan",
        "float",
        "empty",
        "empty_group",
    ],
)
def test_vehicle_reports_keep_exact_timeline_references(tmp_path, fault):
    group = {"evidence": "frame.png", "observations": [[0, 2]]}
    vehicle = {
        "item_indices": [0, 2],
        "report": "vehicle.md",
        "evidence_groups": [group],
    }
    summary = {
        "items": [hit(vehicle_id="V1.1"), hit(vehicle_id=None), hit(vehicle_id="V1.1")],
        "vehicles": {"V1.1": vehicle},
    }
    report = tmp_path / "vehicle.md"
    report.touch()
    regression.check_vehicle_reports(summary, tmp_path)
    if fault == "missing":
        report.unlink()
    elif fault == "other":
        group["observations"] = [[0, 1]]
    elif fault == "duplicate":
        group["observations"].append([2])
    elif fault == "omitted":
        group["observations"] = [[0]]
    elif fault == "float":
        group["observations"] = [[0.0, 2]]
    elif fault == "empty":
        group["observations"].append([])
    elif fault == "empty_group":
        group["observations"] = []
    elif fault == "path":
        group["evidence"] = "other.png"
    else:
        summary["vehicles"].clear()
    with pytest.raises(ValueError):
        regression.check_vehicle_reports(summary, tmp_path)
