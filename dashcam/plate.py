"""Format-aware OCR for a selected modern Taiwan car plate."""

import re
import subprocess
from collections import Counter

import cv2 as cv
import numpy as np


def normalize(raw):
    match = re.fullmatch(r"([A-Z]{3})[ -]?([0-9OI]{4})", raw.strip().upper(), re.ASCII)
    if not match:
        return None
    digits = match[2].translate(str.maketrans("OI", "01"))
    if digits == "0000":
        return None
    return f"{match[1]}-{digits}"


def consensus(readings):
    by_frame = {}
    for t, raw in readings:
        if plate := normalize(raw):
            by_frame.setdefault(t, set()).add(plate)
    votes = Counter(next(iter(v)) for v in by_frame.values() if len(v) == 1)
    top = votes.most_common(1)
    winner = (
        top[0][0] if top and top[0][1] >= 3 and top[0][1] * 2 > len(by_frame) else None
    )
    return winner, dict(votes)


def read_rear(car):
    gray = cv.cvtColor(car, cv.COLOR_BGR2GRAY)
    height, w = gray.shape
    for cnt in cv.findContours(
        np.uint8(gray > 160), cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE
    )[0]:
        x, y, u, h = cv.boundingRect(cnt)
        if (
            h >= 10
            and 0.18 * w < u < 0.30 * w
            and 1.8 < u / h < 2.9
            and 0.32 * w < x < 0.53 * w
            and y > 0.35 * height
        ):
            plate = cv.resize(
                gray[y + 2 : y + h - 2, x + 2 : x + u - 2],
                None,
                fx=7,
                fy=7,
                interpolation=cv.INTER_CUBIC,
            )
            for z in (plate, np.uint8(plate > 158) * 255):
                crop = cv.copyMakeBorder(
                    z, 20, 20, 20, 20, cv.BORDER_CONSTANT, value=255
                )
                yield (
                    subprocess.run(
                        [
                            "tesseract",
                            "stdin",
                            "stdout",
                            "--psm",
                            "7",
                            "-c",
                            "tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-",
                        ],
                        input=cv.imencode(".png", crop)[1].tobytes(),
                        capture_output=True,
                        check=True,
                    )
                    .stdout.decode()
                    .strip()
                )
