"""Run openpilot's driving model locally to estimate lane lines and camera motion.

The model file and the frame layout come from https://github.com/commaai/openpilot
(MIT license, copyright Comma.ai). Only the published ONNX file is used.
"""

from pathlib import Path

import cv2 as cv
import numpy as np

from .media import frames
from .model import checksum

WEIGHTS = Path("weights/driving_supercombo.onnx")
SHA256 = "586696c9557db8523c1bf47d21e6dcb6bfd7a6076eab39e550dbaa21cf80840c"
HZ = 20
# Focal length as a share of image width, about a 75 degree horizontal view.
FOCAL = 0.65
# Distances ahead in meters at which the model places each line.
AHEAD = 192 * (np.arange(33) / 32) ** 2
# Intrinsics of the model's narrow and wide 512 x 256 inputs.
NARROW = np.array([[910, 0, 256], [0, 910, 47.6], [0, 0, 1.0]])
WIDE = np.array([[455, 0, 256], [0, 455, 151.8], [0, 0, 1.0]])


class Camera:
    """A level pinhole camera whose straight-ahead direction appears at (x, y)."""

    def __init__(self, x, y, width, height):
        self.x, self.y = x, y
        self.size = np.array([width, height])
        focal = FOCAL * width
        k = np.array([[focal, 0, width / 2], [0, focal, height / 2], [0, 0, 1.0]])
        ahead = np.linalg.inv(k) @ [x * width, y * height, 1]
        ahead /= np.linalg.norm(ahead)
        right = np.cross([0, 1.0, 0], ahead)
        right /= np.linalg.norm(right)
        self.matrix = k @ np.stack([right, np.cross(ahead, right), ahead], axis=1)

    def project(self, right, down, ahead):
        """Map meters relative to the camera to fractions of the image."""
        p = self.matrix @ np.stack(np.broadcast_arrays(right, down, ahead))
        return p[0] / p[2] / self.size[0], p[1] / p[2] / self.size[1]

    def inputs(self, frame):
        """Return the narrow and wide views as 4:2:0 planes in the model's order."""
        views = []
        for k in (NARROW, WIDE):
            view = cv.warpPerspective(
                frame,
                self.matrix @ np.linalg.inv(k),
                (512, 256),
                flags=cv.INTER_LINEAR | cv.WARP_INVERSE_MAP,
                borderMode=cv.BORDER_REPLICATE,
            )
            yuv = cv.cvtColor(view, cv.COLOR_BGR2YUV_I420)
            y, u, v = yuv[:256], yuv[256:320], yuv[320:]
            views.append(
                np.stack(
                    [
                        y[0::2, 0::2],
                        y[1::2, 0::2],
                        y[0::2, 1::2],
                        y[1::2, 1::2],
                        u.reshape(128, 256),
                        v.reshape(128, 256),
                    ]
                )
            )
        return np.stack(views)


def parse(out):
    """Read the parts of the flat output that describe lines and camera motion."""
    return {
        # Four lines from left to right, each as (right, down) meters per distance.
        "lines": out[:264].reshape(4, 33, 2),
        "spread": np.exp(np.clip(out[264:528], None, 11)).reshape(4, 33, 2)[..., 0],
        "prob": 1 / (1 + np.exp(-np.clip(out[528:536], -50, 50)))[1::2],
        # Forward, right and down speed in m/s, then roll, pitch and yaw rates.
        "motion": out[887:893],
    }


class RoadModel:
    def __init__(self):
        if not WEIGHTS.is_file():
            raise ValueError(f"Install the optional lane model first: {WEIGHTS}")
        if checksum(WEIGHTS) != SHA256:
            raise ValueError("Lane model checksum mismatch")
        try:
            import onnxruntime
        except ImportError as exc:
            raise ValueError("Install requirements-lanes.txt first") from exc

        onnxruntime.disable_telemetry_events()
        options = onnxruntime.SessionOptions()
        options.log_severity_level = 3
        self.net = onnxruntime.InferenceSession(
            str(WEIGHTS), options, providers=["CPUExecutionProvider"]
        )
        self.reset()

    def reset(self):
        self.time = None
        self.state = {
            i.name: np.zeros(i.shape, np.uint8 if "uint8" in i.type else np.float32)
            for i in self.net.get_inputs()
            if i.name.startswith("state_")
        }

    def update(self, t, frame, camera):
        if self.time is not None and not 0 < t - self.time <= 0.25:
            self.reset()
        self.time = t
        names = ["outputs", *(f"next_{name}" for name in self.state)]
        out, *state = self.net.run(
            names,
            {
                "new_img": camera.inputs(frame),
                "desire": np.zeros(8, np.float32),
                # Right-hand traffic, as in Taiwan.
                "traffic_convention": np.array([[1, 0]], np.float32),
                "action_t": np.array([[0.2, 0.3]], np.float32),
                **self.state,
            },
        )
        self.state = dict(zip(self.state, state))
        return parse(out[0])


def travel_direction(camera, motion):
    """Find where the camera is heading while it drives straight.

    Return None with under 40 samples (two seconds) above 4 m/s and below 2 degrees
    of yaw per second, or when they disagree by over 4% of the image.
    """
    v = np.array(motion).reshape(-1, 6)
    v = v[(v[:, 0] > 4) & (abs(v[:, 5]) < np.radians(2))]
    if len(v) < 40:
        return None
    x, y = camera.project(v[:, 1], v[:, 2], v[:, 0])
    if any(np.subtract(*np.percentile(p, [75, 25])) > 0.04 for p in (x, y)):
        return None
    return float(np.median(x)), float(np.median(y))


def calibrate(src, model, passes=6):
    """Aim the camera along its own direction of travel, as openpilot does.

    Each pass uses up to 400 straight samples. The aim must settle within 1% of
    the image. Return None when the recording cannot support an estimate.
    """
    aim = (0.5, 0.5)
    for _ in range(passes):
        model.reset()
        motion = []
        straight = 0
        for t, frame, _ in frames(src, HZ):
            camera = Camera(*aim, frame.shape[1], frame.shape[0])
            v = model.update(t, frame, camera)["motion"]
            if t < 1:
                continue
            motion.append(v)
            straight += v[0] > 4 and abs(v[5]) < np.radians(2)
            if straight >= 400:
                break
        found = travel_direction(camera, motion)
        if found is None or not (0.2 < found[0] < 0.8 and 0.05 < found[1] < 0.8):
            return None
        moved = max(abs(a - b) for a, b in zip(found, aim))
        aim = found
        if moved < 0.01:
            return aim
    return None
