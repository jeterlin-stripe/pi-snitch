from importlib.util import find_spec
from pathlib import Path

import cv2

from dashcam.media import inspect

root = Path("data/synthetic")
root.mkdir(exist_ok=True)
path = root / "bus sample.mp4"
image = cv2.resize(
    cv2.imread(str(Path(find_spec("ultralytics").origin).parent / "assets/bus.jpg")),
    (480, 640),
)
writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 15, (480, 640))
for _ in range(45):
    writer.write(image)
writer.release()
if not Path("data/synthetic.json").exists():
    inspect(root, Path("data/synthetic.json"))
