import argparse
import os
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description="Local dashcam review")
    sub = p.add_subparsers(dest="cmd", required=True)
    analyze = sub.add_parser(
        "analyze", help="Run local detectors and build one recording timeline"
    )
    analyze.add_argument("--input", type=Path, required=True)
    analyze.add_argument("--out", type=Path, required=True)
    analyze.add_argument(
        "--no-ocr", action="store_true", help="Skip local Tesseract plate recognition"
    )
    analyze.add_argument(
        "--masks",
        action="store_true",
        help="Include optional local crosswalk segmentation",
    )
    analyze.add_argument(
        "--lanes",
        nargs="?",
        const="paint",
        choices=("paint", "model"),
        help="Include experimental lane preview from paint (default) or the optional driving model",
    )
    lanes = sub.add_parser("lanes", help="Preview lane markings and possible lanes")
    lanes.add_argument("--input", type=Path, required=True)
    lanes.add_argument("--out", type=Path, required=True)
    lanes.add_argument(
        "--analysis", type=Path, help="Existing analyze folder for vehicle tracks"
    )
    lanes.add_argument(
        "--source",
        choices=("paint", "model"),
        default="paint",
        help="Fit visible paint, or use the optional local driving model",
    )
    screen = sub.add_parser(
        "screen", help="Save clips around moments worth a full analysis"
    )
    screen.add_argument("--input", type=Path, required=True)
    screen.add_argument("--out", type=Path, required=True)
    screen.add_argument("--hz", type=float, default=10, help="Samples per second")
    screen.add_argument(
        "--center",
        type=float,
        default=0.5,
        help="Where the camera points while driving straight, across the image",
    )
    live = sub.add_parser(
        "live", help="Record continuously and keep clips around possible events"
    )
    live.add_argument(
        "--input", type=Path, help="Play a local video instead of using the camera"
    )
    place = live.add_mutually_exclusive_group(required=True)
    place.add_argument("--out", type=Path, help="New folder for this recording")
    place.add_argument(
        "--drives",
        type=Path,
        nargs="+",
        help="Folder that gets a new subfolder at each start. "
        "Later folders are used if earlier ones are missing, full or failing",
    )
    live.add_argument("--fps", type=int, default=30, help="Camera frames per second")
    live.add_argument("--hz", type=float, default=10, help="Samples per second")
    live.add_argument("--center", type=float, default=0.5)
    compress = sub.add_parser(
        "compress", help="Shrink the clips saved by live, for example after parking"
    )
    compress.add_argument("folder", type=Path)
    for command in (screen, live):
        command.add_argument(
            "--weights", type=Path, help="Folder with a converted detector"
        )
    regress = sub.add_parser(
        "regress", help="Check local recordings against expected timeline events"
    )
    regress.add_argument("--manifest", type=Path, default=Path("data/regression.json"))
    regress.add_argument(
        "--out",
        type=Path,
        help="Fresh directory, defaults to a timestamped folder under runs",
    )
    regress.add_argument(
        "--jobs", type=int, default=1, help="Concurrent local analyzers"
    )
    regress.add_argument(
        "--rescore",
        type=Path,
        help="Read summaries from a previous regression run without replay",
    )
    wheel = sub.add_parser(
        "wheel",
        help="Check a local file for possible tire contact with double white paint",
    )
    wheel.add_argument(
        "--between",
        action="store_true",
        help="Flag both stripes between estimated wheels in any single frame",
    )
    wheel.add_argument("--input", type=Path, required=True)
    wheel.add_argument("--config", type=Path, default=Path("configs/baseline.yaml"))
    wheel.add_argument("--out", type=Path, required=True)
    for name in ("inspect", "replay", "label", "evaluate"):
        s = sub.add_parser(name)
        if name == "inspect":
            s.add_argument("--input", type=Path, default=Path("data/raw"))
        if name in ("label", "replay"):
            s.add_argument("--manifest", type=Path, default=Path("data/manifest.json"))
            s.add_argument("--split", default="dev")
        if name == "replay":
            s.add_argument("--seconds", type=float)
            s.add_argument("--overlay", nargs=2, type=float, metavar=("START", "END"))
            s.add_argument("--config", type=Path, default=Path("configs/baseline.yaml"))
        if name == "evaluate":
            s.add_argument("--run", type=Path, required=True)
            s.add_argument("--labels", type=Path, default=Path("data/labels"))
        else:
            s.add_argument(
                "--out",
                type=Path,
                default=Path(
                    {
                        "inspect": "data/manifest.json",
                        "label": "data/labels",
                        "replay": "runs/dev",
                    }[name]
                ),
            )
    a = p.parse_args()
    if a.cmd == "lanes":
        from .lane_preview import run

        try:
            return run(a.input, a.out, a.analysis, a.source)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            p.error(str(exc))
    if a.cmd == "screen":
        from .screen import run

        try:
            return run(a.input, a.out, a.hz, a.center, a.weights)
        except (OSError, ValueError) as exc:
            p.error(str(exc))
    if a.cmd == "live":
        # Idle detector threads would otherwise keep every core busy on Linux and
        # starve the recording. The setting is read when the libraries load.
        os.environ.setdefault("OMP_WAIT_POLICY", "passive")
        os.environ.setdefault("GOMP_SPINCOUNT", "0")
        from .live import drive, run

        start, folder = (drive, a.drives) if a.drives else (run, a.out)
        try:
            return start(a.input, folder, a.hz, a.center, a.weights, a.fps)
        except (OSError, ValueError) as exc:
            p.error(str(exc))
    if a.cmd == "compress":
        from .live import compress

        try:
            return compress(a.folder)
        except (OSError, ValueError, KeyError) as exc:
            p.error(str(exc))
    if a.cmd == "regress":
        from .regression import run

        try:
            raise SystemExit(run(a.manifest, a.out, jobs=a.jobs, rescore=a.rescore))
        except (OSError, ValueError, KeyError, TypeError) as exc:
            p.error(str(exc))
    if a.cmd == "analyze":
        from .analyze import analyze_recording

        return analyze_recording(
            a.input, a.out, ocr=not a.no_ocr, masks=a.masks, lanes=a.lanes
        )
    if a.cmd == "wheel":
        if a.between:
            from .wheel_review import analyze_pair

            return analyze_pair(a)
        from .wheel_review import analyze

        analyze(a)
    elif a.cmd == "inspect":
        from .media import inspect

        inspect(a.input.expanduser(), a.out)
    elif a.cmd == "replay":
        if a.seconds is not None and a.seconds <= 0:
            p.error("Expected positive seconds")
        from .replay import replay

        replay(a)
    elif a.cmd == "label":
        from .label import label

        label(a)
    else:
        from .evaluate import evaluate

        evaluate(a.run, a.labels)


main()
