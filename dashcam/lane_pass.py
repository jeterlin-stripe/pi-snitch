"""Fit bright road markings below a rear vehicle box and follow them across it."""

import itertools

import numpy as np


def stripes(gray, box):
    l, _b, r, y = box
    w = r - l
    x = (l + r) / 2
    a = max(0, l - w)
    region = gray[y + 2 : y + round(0.83 * w), a : r + w]
    if region.size == 0:
        return []
    # Use local row brightness to handle changes in exposure.
    mask = region > np.median(region, axis=1)[:, None] + 40
    points = []
    for j, row in enumerate(mask):
        edges = np.flatnonzero(np.diff(np.r_[0, row, 0])).reshape(-1, 2)
        for start, end in edges:
            if 0.065 * w < end - start < 0.40 * w:
                points.append(((start + end) / 2 + a - x, j + 2, end - start))
    if len(points) < 10:
        return []
    u, v, width = np.array(points).T
    ans = []
    # Vote separately for broad and narrow paint so a nearby solid edge
    # cannot drown out a dashed divider. Refit with all nearby stripe centers.
    for sign in [-1, 1]:
        for low, high in [(0, 0.18), (0.18, 0.4)]:
            sel = (width >= low * w) & (width < high * w)
            if sel.sum() < 8:
                continue
            slopes = sign * np.arange(0, 2.51, 0.05)
            votes = np.rint(
                (u[None, :] - slopes[:, None] * v[None, :]) / (0.06 * w)
            ).astype(int)
            bins = np.zeros((len(slopes), 45), int)
            np.add.at(
                bins,
                (np.arange(len(slopes))[:, None], np.clip(votes + 22, 0, 44)),
                sel[None, :].astype(int),
            )
            bins[:, [0, -1]] = 0
            p, q = np.unravel_index(bins.argmax(), bins.shape)
            keep = abs(u - slopes[p] * v - (q - 22) * 0.06 * w) < 0.065 * w
            if keep.sum() < 0.13 * w or np.ptp(v[keep]) < 0.24 * w:
                continue
            slope, shift = np.polyfit(v[keep], u[keep], 1)
            if min(v[keep]) > 0.35 * w:
                continue
            ans.append(
                (
                    shift / w,
                    slope,
                    np.median(width[keep]) / w,
                    min(v[keep]) / w,
                    max(v[keep]) / w,
                    keep.sum() / w,
                )
            )
    return ans


def crossings(observations):
    tracks = []
    for t, lines in observations:
        used = set()
        for line in sorted(lines, key=lambda z: -z[-1]):
            shift, slope, width, _, _, support = line
            if support < 0.18 or abs(shift) > 1.05:
                continue
            matches = []
            for idx, tr in enumerate(tracks):
                last, prev = tr[-1]
                if t - last > 0.46:
                    continue
                dx = abs(shift - prev[0])
                ds = abs(slope - prev[1])
                if (
                    dx < 0.11 + 0.55 * (t - last)
                    and ds < 0.36 + 1.2 * (t - last)
                    and abs(width - prev[2]) < 0.105
                ):
                    matches.append((dx + 0.25 * ds, idx))
            if matches:
                _, idx = min(matches)
                if idx in used:
                    continue
                tracks[idx].append((t, line))
            else:
                idx = len(tracks)
                tracks.append([(t, line)])
            used.add(idx)
    events = []
    for tr in tracks:
        through = -1
        for i, (t, line) in enumerate(tr):
            if i < through:
                continue
            if abs(line[0]) < 0.5:
                continue
            sign = np.sign(line[0])
            for j in range(i + 1, len(tr)):
                if tr[j][0] - t > 7:
                    break
                if sign * tr[j][1][0] > -0.5:
                    continue
                k = max(n for n in range(i, j) if sign * tr[n][1][0] >= 0.5)
                part = tr[k : j + 1]
                if len(part) < 7 or min(abs(z[0]) for _, z in part) > 0.12:
                    break
                if (
                    sum(abs(a[1][0] - b[1][0]) for a, b in itertools.pairwise(part))
                    > 1.65
                ):
                    break
                through = j
                events.append(part)
                break

    return sorted(events, key=lambda event: event[0][0])
