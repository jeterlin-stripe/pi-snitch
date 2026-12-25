"""Store raw camera frames as JPEG segments and pass on small frames for detection.

This runs as its own process between the camera and `live`. The libjpeg-turbo library
needs about a quarter of one Raspberry Pi 5 core for 1080p at 30 frames per second,
where FFmpeg's own JPEG encoder needs most of one.

Input: YUV 4:2:0 frames in video range. Output: small BGR frames.
"""

import ctypes as C
import ctypes.util
import subprocess
import sys
from pathlib import Path

QUALITY = 75
# Constants from turbojpeg.h.
SUBSAMPLED, NO_REALLOC = 2, 1024
FILES = (
    "/usr/lib/aarch64-linux-gnu/libturbojpeg.so.0",
    "/opt/homebrew/lib/libturbojpeg.dylib",
)


def library():
    """Return the path of libjpeg-turbo, or None."""
    found = next((f for f in FILES if Path(f).exists()), None)
    return found or ctypes.util.find_library("turbojpeg")


class Encoder:
    """Compress YUV 4:2:0 frames of one size."""

    def __init__(self, width, height, quality=QUALITY):
        lib = C.CDLL(library())
        lib.tjInitCompress.restype = C.c_void_p
        lib.tjBufSize.restype = C.c_ulong
        lib.tjGetErrorStr2.restype = C.c_char_p
        lib.tjGetErrorStr2.argtypes = [C.c_void_p]
        lib.tjCompressFromYUV.argtypes = [
            *(C.c_void_p, C.c_void_p, C.c_int, C.c_int, C.c_int, C.c_int),
            *(C.POINTER(C.c_void_p), C.POINTER(C.c_ulong), C.c_int, C.c_int),
        ]
        self.lib, self.handle = lib, C.c_void_p(lib.tjInitCompress())
        self.shape = width, height
        self.quality = quality
        self.room = lib.tjBufSize(width, height, SUBSAMPLED)
        self.buffer = C.create_string_buffer(self.room)

    def __call__(self, frame):
        w, h = self.shape
        size = C.c_ulong(self.room)
        target = C.c_void_p(C.addressof(self.buffer))
        failed = self.lib.tjCompressFromYUV(
            *(self.handle, frame.ctypes.data, w, 1, h, SUBSAMPLED),
            *(C.byref(target), C.byref(size), self.quality, NO_REALLOC),
        )
        if failed:
            raise ValueError(self.lib.tjGetErrorStr2(self.handle).decode())
        return memoryview(self.buffer)[: size.value]


def main(folder, width, height, fps, hz, small_width, small_height, segment):
    import cv2 as cv
    import numpy as np

    cv.setNumThreads(1)
    y = width * height
    levels = np.arange(256.0)
    # JPEG pictures use the full range of values.
    light = np.clip(np.rint((levels - 16) * 255 / 219), 0, 255).astype(np.uint8)
    color = np.clip(np.rint((levels - 128) * 255 / 224 + 128), 0, 255).astype(np.uint8)
    encode = Encoder(width, height)
    raw = np.empty(y * 3 // 2, np.uint8)
    rows = raw.reshape(-1, width)
    full = np.empty_like(rows)
    store = subprocess.Popen(
        [
            *("ffmpeg", "-nostdin", "-v", "error", "-f", "mjpeg"),
            *("-framerate", str(fps), "-i", "-", "-c", "copy", "-f", "segment"),
            *("-segment_time", str(segment), "-segment_format", "matroska"),
            *("-segment_list_type", "csv", "-segment_list", f"{folder}/segments.csv"),
            f"{folder}/%07d.mkv",
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
    )
    source, output = sys.stdin.buffer, sys.stdout.buffer
    count = sent = 0
    while source.readinto(raw) == len(raw):
        cv.LUT(rows[:height], light, dst=full[:height])
        cv.LUT(rows[height:], color, dst=full[height:])
        store.stdin.write(encode(full))
        if count >= round(sent * fps / hz):
            size = small_width, small_height
            half = small_width // 2, small_height // 2
            planes = [(rows[:height], size)]
            for part in raw[y:].reshape(2, height // 2, width // 2):
                planes.append((part, half))
            small = np.concatenate([cv.resize(p, s).ravel() for p, s in planes])
            image = small.reshape(small_height * 3 // 2, small_width)
            output.write(cv.cvtColor(image, cv.COLOR_YUV2BGR_I420).data)
            output.flush()
            sent += 1
        count += 1
    store.stdin.close()
    return store.wait()


if __name__ == "__main__":
    folder, *numbers = sys.argv[1:]
    raise SystemExit(
        main(
            folder,
            *(int(float(n)) if float(n).is_integer() else float(n) for n in numbers),
        )
    )
