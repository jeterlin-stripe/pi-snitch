from importlib.util import find_spec
from pathlib import Path

import cv2
import yaml

from dashcam.model import Detector

cfg = yaml.safe_load(Path("configs/baseline.yaml").read_text())
model = Detector(cfg)
model.reset()
frame = cv2.imread(str(Path(find_spec("ultralytics").origin).parent / "assets/bus.jpg"))
for i in range(3):
    rows = model.track(model.detect(frame))
    print(rows)
    assert any(int(r[6]) == 5 for r in rows)
