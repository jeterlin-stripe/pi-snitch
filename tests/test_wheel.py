import numpy as np
import pytest

from dashcam.wheel import episodes, inspect_car

CFG = {
    "min_width": 120,
    "brightness": 106,
    "dark": 34,
    "min_samples": 3,
    "max_gap": 0.1,
}
BOX = (120, 80, 520, 300)


def scene(tire=40, stripes=(192, 225), color=(215, 215, 215), gap=0):
    image = np.full((400, 640, 3), 70, np.uint8)
    image[265:300, 180 : 180 + tire] = 15
    for x in stripes:
        image[300 + gap : 390, x : x + 17] = color
    return image


@pytest.mark.parametrize("mirror", [False, True])
@pytest.mark.parametrize("shift", [0, -33])
def test_tire_over_either_stripe(mirror, shift):
    frame = scene(stripes=(192 + shift, 225 + shift), gap=8)
    if mirror:
        frame = frame[:, ::-1].copy()
    (hit,) = inspect_car(frame, BOX, CFG)
    assert hit["wheel"] == ("right" if mirror else "left")
    assert hit["stripe"] == ("right" if mirror ^ bool(shift) else "left")
    assert 6 <= hit["gap_px"] <= 10
    assert abs(hit["tread"][2] - 300) <= 1


@pytest.mark.parametrize(
    "options",
    [
        {"tire": 0},
        {"tire": 110},
        {"stripes": ()},
        {"stripes": (192,)},
        {"stripes": (270, 303)},
        {"color": (0, 255, 255)},
        {"gap": 30},
    ],
)
def test_reject_unrelated_features(options):
    assert inspect_car(scene(**options), BOX, CFG) == []


def test_repeated_overlap_needs_no_change_of_lane():
    hits = [
        {"track": "A", "wheel": "left", "stripe": "left", "time_s": t}
        for t in [1, 1.05, 1.10]
    ]
    assert episodes(hits, CFG) == [hits]
    assert not episodes(hits[:2], CFG)
    for change in [
        {"track": "B"},
        {"wheel": "right"},
        {"stripe": "right"},
        {"time_s": 1.3},
        {"time_s": 1.05},
    ]:
        assert not episodes([*hits[:2], hits[2] | change], CFG)


def paired_scene(**kwargs):
    frame = scene(**kwargs)
    frame[265:300, 420:460] = 15
    return frame


def test_single_frame_between_wheels():
    from dashcam.straddle import straddle

    frame = paired_scene(stripes=(270, 305))
    hit = straddle(frame, BOX, CFG)
    assert hit["clearance_px"] > 0
    assert len(hit["wheels"]) == len(hit["stripes"]) == 2
    assert straddle(frame, (120, 150, 520, 300), CFG) is None
    assert straddle(scene(stripes=(270, 305)), BOX, CFG) is None


@pytest.mark.parametrize("marks", [(270,), (192, 225), (390, 425), (470, 500), ()])
def test_pair_must_fit_entirely_between_wheels(marks):
    from dashcam.straddle import straddle

    assert straddle(paired_scene(stripes=marks), BOX, CFG) is None
