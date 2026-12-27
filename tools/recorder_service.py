"""Print a systemd service that starts the recorder with the Raspberry Pi.

Nothing is installed. The review guide shows how to use the output.
"""

import argparse
import getpass
import sys
from pathlib import Path

UNIT = """[Unit]
Description=Dashcam recorder
StartLimitIntervalSec=0

[Service]
Type=notify
User={user}
WorkingDirectory={root}
ExecStart={python} -m dashcam live --drives runs/drives --weights {weights}
Restart=always
RestartSec=3
# Loading the detector takes a few seconds. After that, silence means a hang.
TimeoutStartSec=120
WatchdogSec=60
# Only the recorder gets the signal. It then ends the camera and saves the open clip.
KillMode=mixed
TimeoutStopSec=60
# Footage stays on this device.
IPAddressDeny=any
NoNewPrivileges=yes

[Install]
WantedBy=multi-user.target
"""


def unit(root, python, user, weights="weights/yolo26n_ncnn_model"):
    for value in map(str, (root, python, user, weights)):
        if any(c.isspace() or c in "%$\"'\\" for c in value):
            raise ValueError(
                f"Use a path without spaces or special characters: {value}"
            )
    return UNIT.format(root=root, python=python, user=user, weights=weights)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights", default="weights/yolo26n_ncnn_model")
    a = p.parse_args()
    root = Path(__file__).resolve().parents[1]
    # The path of the virtual environment has to stay, so links are not resolved.
    print(unit(root, sys.executable, getpass.getuser(), a.weights), end="")
