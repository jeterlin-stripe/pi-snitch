"""Convert the pinned detector to NCNN, which runs faster on Arm processors.

Half precision takes about half as long as full precision on a Raspberry Pi 5.

Run this once during connected setup, after installing requirements-ncnn.txt.
"""

import argparse
import json
import shutil
import tempfile
from pathlib import Path

import yaml

import dashcam  # noqa: F401, sets the offline options before importing Ultralytics
from dashcam.model import checksum
from dashcam.screen import SIZE


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("weights/yolo26n_ncnn_model"))
    out = p.parse_args().out
    cfg = yaml.safe_load(Path("configs/baseline.yaml").read_text())
    if checksum(cfg["weights"]) != cfg["sha256"]:
        raise SystemExit("Weight checksum mismatch")
    if out.exists() or not out.name.endswith("_ncnn_model"):
        raise SystemExit("Choose a new folder whose name ends in _ncnn_model")
    from ultralytics import YOLO

    with tempfile.TemporaryDirectory() as folder:
        source = Path(folder) / "yolo26n.pt"
        shutil.copyfile(cfg["weights"], source)
        options = {"format": "ncnn", "imgsz": SIZE, "device": "cpu", "quantize": 16}
        made = Path(YOLO(str(source)).export(**options))
        files = {f.name: checksum(f) for f in sorted(made.iterdir()) if f.is_file()}
        record = {"source_sha256": cfg["sha256"], "size": SIZE, "files": files}
        (made / "converted.json").write_text(json.dumps(record, indent=2) + "\n")
        shutil.copytree(made, out)
    print("Saved", out)


if __name__ == "__main__":
    main()
