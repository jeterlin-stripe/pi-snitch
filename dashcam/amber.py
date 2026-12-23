import cv2 as cv
import numpy as np


def patch(car):
    # Find the densest amber patch in the rear lamp height range.
    small = cv.resize(car, (160, 100), interpolation=cv.INTER_AREA)
    mask = cv.inRange(
        cv.cvtColor(small, cv.COLOR_BGR2HSV), (7, 65, 135), (35, 255, 255)
    )
    mask[:19] = 0
    mask[68:] = 0
    heat = cv.boxFilter(
        mask, cv.CV_32F, (43, 19), normalize=False, borderType=cv.BORDER_CONSTANT
    )
    _, peak, _, (x, y) = cv.minMaxLoc(heat)
    if peak < 255 * 52:
        return None
    a = max(0, x - 21)
    b = max(0, y - 9)
    yy, xx = np.nonzero(mask[b : y + 10, a : x + 22])
    return (float((xx.mean() + a) / 160), float((yy.mean() + b) / 100), len(xx))


def _groups(rows, gap):
    """Split amber samples at dark frames. A longer time gap starts a new segment."""
    groups = []
    current = []
    previous = None
    segment = 0
    for t, spot in rows:
        if previous is not None and t - previous > gap:
            segment += 1
            current = []
        previous = t
        if spot is None:
            current = []
            continue
        if not current:
            current = []
            groups.append((segment, current))
        current.append((t, spot))
    return groups


def amber_activity(rows):
    """Decide from 10 Hz samples whether native frames deserve a pulse check.

    Samples from 15, 24 and 25 fps video can be up to 0.134 s apart, and a short
    flash can leave just one. Allow 0.16 s per step in every timing limit. This
    is a trigger only. `amber_runs` on native frames decides what counts.
    """
    step = 0.16
    flashes = []
    for seg, group in _groups(rows, step):
        start, end = group[0][0], group[-1][0]
        if end - start <= 0.65:
            x, y = np.median([spot[:2] for _, spot in group], axis=0)
            flashes.append((seg, (start + end) / 2, x, y))
    for a, b, c in zip(flashes, flashes[1:], flashes[2:]):
        short, long = sorted((b[1] - a[1], c[1] - b[1]))
        if (
            a[0] == c[0]
            and short >= 0.38 - step
            and long <= min(1.25 + step, 1.3 * short + 2 * step)
            and all(
                abs(u[2] - v[2]) <= 0.30 and abs(u[3] - v[3]) <= 0.2
                for u, v in ((a, b), (b, c))
            )
        ):
            return True
    return False


def amber_runs(rows):
    """Require three similarly spaced flashes with intervening observed dark frames."""
    pulses = []
    for seg, group in _groups(rows, 0.12):
        start, end = group[0][0], group[-1][0]
        if len(group) < 3 or not 0.08 <= end - start <= 0.65:
            continue
        x, y = np.median([spot[:2] for _, spot in group], axis=0)
        pulses.append((seg, start, end, (start + end) / 2, float(x), float(y)))
    keep = set()
    for i in range(len(pulses) - 2):
        a, b, c = pulses[i : i + 3]
        if a[0] != c[0]:
            continue
        short, long = sorted((b[3] - a[3], c[3] - b[3]))
        if short < 0.38 or long > 1.25 or long > 1.3 * short:
            continue
        if min(b[1] - a[2], c[1] - b[2]) < 0.08:
            continue
        if any(
            abs(u[4] - v[4]) > 0.30 or abs(u[5] - v[5]) > 0.2
            for u, v in ((a, b), (b, c))
        ):
            continue
        keep.update((i, i + 1, i + 2))
    return [list(pulses[i][1:]) for i in sorted(keep)]
