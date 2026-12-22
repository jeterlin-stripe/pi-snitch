"""Offline lane-change candidate review."""

import os
from pathlib import Path

os.environ.update(
    YOLO_OFFLINE="true",
    YOLO_AUTOINSTALL="false",
    YOLO_VERBOSE="false",
    YOLO_CONFIG_DIR=str(Path(".cache/yolo").resolve()),
    MPLCONFIGDIR=str(Path(".cache/mpl").resolve()),
    DO_NOT_TRACK="1",
)
