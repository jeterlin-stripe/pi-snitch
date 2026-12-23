import json

import pytest

from dashcam.identity import Vehicles
from dashcam.identity_review import evaluate, review


def comparison(rows, first, second):
    tracks = Vehicles(rows)
    items = []
    anchors = []
    for i, (t, track) in enumerate([first, second]):
        items.append(
            {
                "detector": "cars",
                "track": track,
                "kind": "turn",
                "start": t,
                "end": t,
            }
        )
        box = next(
            z[:4] for sec, objects in rows if sec == t for z in objects if z[4] == track
        )
        anchors.append({"time_s": t, "item_index": i, "box_xyxy_px": box})
    original = {"source_sha256": "demo", "items": [dict(e) for e in items]}
    groups = tracks.group(items, {})
    current = {"source_sha256": "demo", "items": items[::-1], "vehicles": groups}
    label = {
        "source_sha256": "demo",
        "question": "same_vehicle",
        "same_vehicle": False,
        "anchors": anchors,
    }
    return label, original, current, tracks


def car(track, x):
    return [x, 0, x + 80, 60, track, 0.9, 2, 0]


@pytest.mark.parametrize("scene", ["adjacent", "passing", "replacement", "return"])
def test_different_vehicles_are_separate_even_with_similar_boxes(scene):
    if scene == "adjacent":
        rows = [(i / 10, [car(1, i), car(2, 82 + i)]) for i in range(10)]
    elif scene == "passing":
        rows = [(i / 10, [car(1, i * 10), car(2, 90 - i * 10)]) for i in range(10)]
    elif scene == "replacement":
        rows = [(i / 10, [car(1 if i < 5 else 2, 0)]) for i in range(10)]
    else:
        rows = [(0, [car(1, 0)]), (0.1, []), (0.8, []), (0.9, [car(2, 0)])]
    args = comparison(rows, (0, 1), (0.9, 2))
    assert evaluate(*args)[0] == "agree"


def test_raw_id_reuse_after_jump_is_not_an_identity():
    rows = [(i / 10, [car(1, 0 if i < 5 else 220)]) for i in range(10)]
    args = comparison(rows, (0, 1), (0.9, 1))
    assert evaluate(*args)[0] == "agree"


def test_unresolved_is_not_a_successful_separation():
    rows = [(0, [car(1, 0)]), (0.1, [car(2, 0)])]
    label, original, current, tracks = comparison(rows, (0, 1), (0.1, 2))
    item = current["items"][0]
    item["vehicle_id"] = None
    assert evaluate(label, original, current, tracks)[0] == "unresolved"
    item["vehicle_id"] = "V2.1"
    label["anchors"][1]["box_xyxy_px"] = [200, 0, 280, 60]
    assert evaluate(label, original, current, tracks)[0] == "unresolved"
    current["source_sha256"] = "different"
    with pytest.raises(ValueError, match="mismatch"):
        evaluate(label, original, current, tracks)


def test_offline_identity_review_flags_false_merge_and_keeps_unsure(tmp_path):
    rows = [(0, [car(4, 0)]), (0.1, [car(4, 5)])]
    label, original, current, _ = comparison(rows, (0, 4), (0.1, 4))
    old = tmp_path / "old"
    run = tmp_path / "run"
    case = run / "road"
    labels = tmp_path / "labels"
    for folder in (old, case, labels):
        folder.mkdir(parents=True)
    (old / "summary.json").write_text(json.dumps(original))
    (case / "summary.json").write_text(json.dumps(current))
    (case / "tracks.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    for n, value in enumerate([False, True, None]):
        data = dict(label, run=str(old), same_vehicle=value)
        (labels / f"review-{n}.json").write_text(json.dumps(data))
    out = tmp_path / "out"
    assert review(labels, run, out) == 1
    assert [r["status"] for r in json.loads((out / "results.json").read_text())] == [
        "disagree",
        "agree",
        "skipped",
    ]
    with pytest.raises(FileExistsError):
        review(labels, run, out)
