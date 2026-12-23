import numpy as np
import pytest

from dashcam.amber import amber_activity, amber_runs, patch
from tools.signal_review import plate_side


def example():
    car = np.zeros((100, 160, 3), np.uint8)
    car[42:50, 74:92] = (0, 145, 255)
    spot = patch(car)
    return [(i / 30, spot if i % 20 < 8 else None) for i in range(60)]


def test_oblique_indicator_and_uncertain_text():
    rows = example()
    assert len(amber_runs(rows)) == 3
    anchors = {0: ("ABC-1234", 0.21, []), 20 / 30: ("ABD-1234", 0.22, [])}
    assert plate_side(rows, anchors)[1] == "right"
    anchors[0] = ("ABC-1234", 0.83, [])
    assert plate_side(rows, anchors)[1] is None


def test_reflections_and_gaps():
    rows = example()
    assert not amber_runs(rows[:40])
    assert not amber_runs(rows[:10] + rows[18:])
    assert not amber_runs([(t, rows[0][1]) for t, _ in rows])
    assert not amber_runs(
        [(t, (0.05, 0.5, 100) if 0.6 < t < 1 and spot else spot) for t, spot in rows]
    )


def test_reject_red_and_road():
    car = np.zeros((100, 160, 3), np.uint8)
    car[42:50, 74:92] = (0, 0, 255)
    car[82:94, 34:72] = (0, 145, 255)
    assert patch(car) is None


def sampled(fps, on, period, phase=0.0, seconds=6):
    """Native rows and the subset the decoder keeps at 10 Hz."""
    spot = (0.3, 0.4, 100)
    native = [
        (i / fps, spot if (i / fps + phase) % period < on else None)
        for i in range(round(seconds * fps))
    ]
    kept = []
    due = 0
    for t, value in native:
        if t + 1e-6 >= due:
            kept.append((t, value))
            due = (int(t * 10 + 1e-6) + 1) / 10
    return native, kept


@pytest.mark.parametrize("fps", [15, 20, 24, 24000 / 1001, 25, 30000 / 1001, 30, 60])
@pytest.mark.parametrize(
    "on,period", [(0.25, 0.5), (0.25, 0.66), (0.33, 0.66), (0.4, 0.8)]
)
def test_sampled_trigger_keeps_native_flashes(fps, on, period):
    for phase in np.linspace(0, period, 12, endpoint=False):
        native, kept = sampled(fps, on, period, phase)
        assert amber_runs(native)
        assert amber_activity(kept)


def test_sampled_trigger_rejects_other_amber():
    spot = (0.3, 0.4, 100)
    times = [i / 10 for i in range(60)]
    assert not amber_activity([])
    assert not amber_activity([(t, None) for t in times])
    assert not amber_activity([(t, spot) for t in times])
    # Two isolated reflections, or three at unrelated times.
    assert not amber_activity([(t, spot if t in (1.0, 1.7) else None) for t in times])
    assert not amber_activity(
        [(t, spot if t in (0.5, 1.0, 4.0) else None) for t in times]
    )
    # Reflections that jump across the car.
    far = {1.0: (0.1, 0.4, 99), 1.7: (0.9, 0.4, 99), 2.4: (0.1, 0.4, 99)}
    assert not amber_activity([(t, far.get(t)) for t in times])
    # A missing stretch of track cannot join flashes on either side.
    _, kept = sampled(30, 0.33, 0.66)
    assert not amber_activity([r for r in kept if r[0] < 1.2 or r[0] > 5.0])
