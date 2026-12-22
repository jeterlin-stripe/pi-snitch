"""Decode in a separate process so PyAV and OpenCV never load conflicting macOS libraries."""

import struct
import sys
from pathlib import Path

import av
import numpy as np

HEADER = struct.Struct("<ddII")


def native(path):
    with av.open(
        str(Path(path).resolve()),
        options={
            "protocol_whitelist": "file",
            "format_whitelist": "mov,avi,matroska,mpegts,mpeg",
        },
    ) as src:
        stream = next(
            s
            for s in src.streams.video
            if not s.disposition & av.stream.Disposition.attached_pic
        )
        stream.codec_context.options = {"err_detect": "explode"}
        first = None
        for f in src.decode(stream):
            if f.pts is None or f.is_corrupt:
                raise ValueError("Corrupt frame or missing PTS")
            if first is None:
                first = f.pts
            yield float((f.pts - first) * f.time_base), f


def stream(path, hz, offset, stop):
    output = sys.stdout.buffer
    due = offset
    for t, f in native(path):
        if stop and t + offset >= stop:
            break
        if hz and t + offset + 1e-7 < due:
            continue
        if hz:
            due = (int((t + offset + 1e-7) * hz) + 1) / hz
        frame = np.ascontiguousarray(
            np.rot90(f.to_ndarray(format="bgr24"), int(f.rotation / 90))
        )
        h, w = frame.shape[:2]
        output.write(HEADER.pack(t, float(f.duration * f.time_base), h, w))
        output.write(frame.data)


if __name__ == "__main__":
    if sys.argv[1] == "scan":
        import json

        from .media import scan_native

        print(json.dumps(scan_native(Path(sys.argv[2]))))
    else:
        stream(sys.argv[1], *map(float, sys.argv[2:]))
