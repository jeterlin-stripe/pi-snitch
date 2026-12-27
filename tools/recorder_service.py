"""Print a systemd service that starts the recorder with the Raspberry Pi.

Nothing is installed. The review guide shows how to use the output.
"""

import argparse
import getpass
import sys
from pathlib import Path

DRIVES = ("runs/drives",)
WEIGHTS = "weights/yolo26n_ncnn_model"

UNIT = """[Unit]
Description=Dashcam recorder
StartLimitIntervalSec=0
# Wait for the disks with these folders, but start without them too.
WantsMountsFor={mounts}

[Service]
Type=notify
User={user}
WorkingDirectory={root}
ExecStart={python} -m dashcam live --drives {drives} --weights {weights}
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


def unit(root, python, user, drives=DRIVES, weights=WEIGHTS):
    for value in map(str, (root, python, user, weights, *drives)):
        if any(c.isspace() or c in "%$\"'\\" for c in value):
            raise ValueError(
                f"Use a path without spaces or special characters: {value}"
            )
    return UNIT.format(
        root=root,
        python=python,
        user=user,
        weights=weights,
        drives=" ".join(map(str, drives)),
        mounts=" ".join(str(Path(root) / d) for d in drives),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--drives",
        nargs="+",
        default=DRIVES,
        help="Folders for recordings, in order of preference",
    )
    p.add_argument("--weights", default=WEIGHTS)
    a = p.parse_args()
    root = Path(__file__).resolve().parents[1]
    # The path of the virtual environment has to stay, so links are not resolved.
    print(unit(root, sys.executable, getpass.getuser(), a.drives, a.weights), end="")
