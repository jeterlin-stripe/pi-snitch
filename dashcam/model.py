import hashlib
from argparse import Namespace
from pathlib import Path


def checksum(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


class Detector:
    def __init__(self, cfg):
        p = Path(cfg["weights"]).resolve()
        if not p.is_file():
            raise FileNotFoundError("Install weights before offline replay: " + str(p))
        if checksum(p) != cfg["sha256"]:
            raise ValueError("Weight checksum mismatch")
        from ultralytics import YOLO, settings

        if settings["sync"]:
            settings.update({"sync": False})
        self.net = YOLO(str(p), task="detect")
        self.cfg = cfg

    def detect(self, frame):
        return (
            self.net.predict(
                frame,
                device="cpu",
                imgsz=self.cfg["size"],
                rect=False,
                conf=self.cfg["tracker"]["track_low_thresh"],
                classes=[2, 3, 5, 7],
                verbose=False,
                save=False,
            )[0]
            .boxes.cpu()
            .numpy()
        )

    def reset(self):
        from ultralytics.trackers.byte_tracker import BYTETracker

        self.tracker = BYTETracker(Namespace(**self.cfg["tracker"]))

    def track(self, boxes):
        return self.tracker.update(boxes)
