import numpy as np
import pytest

from dashcam.pedestrian import candidates, crossing


@pytest.mark.parametrize(
    ("locations", "expected"),
    [
        ([140, 230, 320, 410], 4),
        ([140, 230, 320], 0),
        ([140, 230, 360, 420], 0),
        ([], 0),
    ],
)
def test_crossing(locations, expected):
    frame = np.full((400, 600, 3), 80, np.uint8)
    for x in locations:
        frame[210:230, x : x + 32] = 220
    frame[:, 333:338] = 80
    assert len(crossing(frame, [90, 100, 130, 200])) == expected


def scenario():
    rows = []
    for i in range(12):
        x = 380 - 30 * i
        obs = {1: {"box": [x, 110, x + 120, 235], "kind": 2, "bars": []}}
        if i <= 2 or i >= 9:
            obs[2 if i <= 2 else 3] = {
                "box": [225, 100, 255, 200],
                "kind": 0,
                "bars": [[20, 40, 210]],
            }
        rows.append((i / 10, obs))
    return rows


def test_single_event_after_reidentification():
    (event,) = candidates(scenario())
    assert event["before_s"] == 0.2 and event["after_s"] == 0.9
    assert event["vehicle"] == 1 and len(event["overlap_samples_s"]) >= 3


@pytest.mark.parametrize("missing", ["paint", "motion", "overlap", "return"])
def test_no_event_without_evidence(missing):
    rows = scenario()
    for t, obs in rows:
        if missing == "paint" and 3 in obs:
            obs[3]["bars"] = []
        if missing == "motion":
            obs[1]["box"] = [190, 110, 310, 235]
        if missing == "overlap":
            obs[1]["box"][3] = 150
        if missing == "return":
            obs.pop(3, None)
    assert not candidates(rows)
