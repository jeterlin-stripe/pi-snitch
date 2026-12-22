"""Inspect local clips without decoding frames or modifying the originals."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

EXTENSIONS = {".avi", ".mov", ".mp4", ".m4v", ".mkv", ".ts", ".mts", ".m2ts"}


def clips(root):
    if root.is_file():
        return [root] if root.suffix.lower() in EXTENSIONS else []
    return sorted(
        p
        for p in root.rglob("*")
        if p.suffix.lower() in EXTENSIONS
        and not p.name.startswith("._")
        and not p.is_symlink()
        and p.is_file()
    )


def probe(path):
    result = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-protocol_whitelist",
            "file",
            "-format_whitelist",
            "mov,avi,matroska,mpegts,mpeg",
            "-select_streams",
            "V:0",
            "-show_entries",
            "stream=codec_name,width,height,avg_frame_rate,nb_frames:format=duration",
            "-of",
            "json",
            str(path.resolve()),
        ],
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
    )
    if result.returncode:
        raise ValueError(result.stderr.strip() or "ffprobe failed")
    info = json.loads(result.stdout)
    if not info.get("streams"):
        raise ValueError("No video stream")
    return {**info["streams"][0], **info.get("format", {})}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    paths = clips(parser.parse_args().source.expanduser())
    if not paths:
        parser.error("No supported local video files found")
    failed = False
    for path in paths:
        try:
            record = probe(path)
        except (OSError, ValueError, subprocess.TimeoutExpired) as exc:
            record = {"error": str(exc)}
            failed = True
        print(json.dumps({"path": str(path), **record}, ensure_ascii=False), flush=True)
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
