"""Cut dashcam clips and show them on a private review page over Tailscale."""

import argparse
import json
import os
import re
import secrets
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

PAGE = Path(__file__).resolve().parents[1] / "assets" / "page.html"
ANSWERS = ["Violation", "Nothing", "Not sure"]
HOURS = 12
TAILSCALE = "/Applications/Tailscale.app/Contents/MacOS/Tailscale"


def read_spec(folder):
    spec = json.loads((folder / "spec.json").read_text())
    spec.setdefault("title", "Clip review")
    spec.setdefault("answers", ANSWERS)
    ids = [z["id"] for z in spec["items"]]
    if not ids or len(set(ids)) < len(ids) or "other" in ids:
        raise SystemExit("Give each clip its own id, other than 'other'")
    for z in spec["items"]:
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,40}", z["id"]):
            raise SystemExit(f"Use letters, digits, - or _ in the id {z['id']!r}")
        if not 0 <= z["start"] <= z["end"]:
            raise SystemExit(f"Clip {z['id']}: start has to come before end")
        if bool(z.get("tracks")) != bool(z.get("track_ids")):
            raise SystemExit(f"Clip {z['id']}: give both tracks and track_ids")
        if not Path(z["video"]).is_file():
            raise SystemExit(f"Clip {z['id']}: video not found")
    return spec


# --- Cutting ---------------------------------------------------------------


class Path2D:
    """Box of one track over time, interpolated across short gaps."""

    def __init__(self, rows, key):
        found = [(t, q[:4]) for t, boxes in rows for q in boxes if int(q[4]) == key]
        if not found:
            raise SystemExit(f"Track {key} is not in the track file")
        self.times = [t for t, _ in found]
        self.boxes = [b for _, b in found]

    def at(self, t):
        import bisect

        if not self.times[0] - 0.05 <= t <= self.times[-1] + 0.05:
            return None
        if len(self.times) == 1:
            return self.boxes[0]
        i = min(max(bisect.bisect_left(self.times, t), 1), len(self.times) - 1)
        a, b = self.times[i - 1], self.times[i]
        if b - a > 0.35:
            return None
        u = min(max((t - a) / (b - a), 0), 1)
        return [(1 - u) * p + u * q for p, q in zip(self.boxes[i - 1], self.boxes[i])]


def encoder(path, width, height, rate):
    return subprocess.Popen(
        [
            *("ffmpeg", "-nostdin", "-v", "error", "-y", "-f", "rawvideo"),
            *("-pix_fmt", "bgr24", "-s", f"{width}x{height}", "-r", str(rate)),
            *("-i", "-", "-c:v", "libx264", "-crf", "21", "-preset", "fast"),
            *("-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)),
        ],
        stdin=subprocess.PIPE,
    )


def cut_one(item, clips):
    import cv2 as cv
    import numpy as np

    from dashcam.media import frame_rate, frames

    start, end = item["start"], item["end"]
    begin = max(0, start - item.get("before", 5))
    stop = end + item.get("after", 4)
    moments = item.get("moments") or [[start, end]]
    paths = []
    if item.get("tracks"):
        rows = map(json.loads, Path(item["tracks"]).read_text().splitlines())
        rows = list(rows)
        paths = [Path2D(rows, int(k)) for k in item["track_ids"]]
    rate = frame_rate(Path(item["video"]))
    out = {}
    view = None
    boxed = count = 0
    for t, frame, _ in frames(item["video"], 0, 0, stop):
        if t < begin:
            continue
        h, w = frame.shape[:2]
        if not out:
            tall = round(1280 * h / w / 2) * 2
            out["wide"] = encoder(clips / f"{item['id']}-wide.mp4", 1280, tall, rate)
            if paths:
                name = clips / f"{item['id']}-close.mp4"
                out["close"] = encoder(name, 960, 540, rate)
        count += 1
        boxes = [b for b in (p.at(t) for p in paths) if b]
        boxed += bool(boxes)
        # Flags can last one frame, so hold the color long enough to notice.
        hot = any(a - 0.3 <= t <= b + 0.3 for a, b in moments)
        marked = frame.copy()
        for box in boxes:
            l, top, r, y = map(round, box)
            color, line = ((60, 200, 255), 5) if hot else ((240, 240, 240), 2)
            cv.rectangle(marked, (l - 6, top - 6), (r + 6, y + 6), color, line)
        small = cv.resize(marked, (1280, tall), interpolation=cv.INTER_AREA)
        out["wide"].stdin.write(small.tobytes())
        if not paths:
            continue
        if boxes:
            left, right = min(b[0] for b in boxes), max(b[2] for b in boxes)
            widest = max(b[2] - b[0] for b in boxes)
            want = (
                (left + right) / 2,
                max(b[3] for b in boxes),
                max(0.22 * w, 1.9 * widest),
            )
        else:
            want = view or (w / 2, 0.6 * h, 0.4 * w)
        view = tuple(0.9 * p + 0.1 * q for p, q in zip(view, want)) if view else want
        across = min(view[2], w, h * 16 / 9)
        down = across * 9 / 16
        l = int(np.clip(view[0] - across / 2, 0, w - across))
        top = int(np.clip(view[1] - 0.65 * down, 0, h - down))
        crop = frame[top : top + int(down), l : l + int(across)]
        out["close"].stdin.write(cv.resize(crop, (960, 540)).tobytes())
    if not out:
        raise SystemExit(f"Clip {item['id']}: the video ends before the clip starts")
    for process in out.values():
        process.stdin.close()
        if process.wait():
            raise SystemExit(f"Clip {item['id']}: encoding failed")
    if paths and not boxed:
        raise SystemExit(f"Clip {item['id']}: the tracks do not appear in this clip")
    print(f"{item['id']}: {count} frames, box in {boxed}", flush=True)
    return {
        "id": item["id"],
        "title": item["title"],
        "question": item["question"],
        "at": round(start - begin, 2),
        "views": list(out),
    }


def cut(folder):
    sys.path.insert(0, os.getcwd())
    spec = read_spec(folder)
    clips = folder / "clips"
    clips.mkdir(exist_ok=True)
    items = [cut_one(z, clips) for z in spec["items"]]
    (folder / "clips.json").write_text(json.dumps(items, indent=2) + "\n")


# --- Page ------------------------------------------------------------------


def handler(folder, token, allowed):
    spec = read_spec(folder)
    items = json.loads((folder / "clips.json").read_text())
    videos = {f"{z['id']}-{v}.mp4" for z in items for v in z["views"]}
    names = {z["id"] for z in items} | ({"other"} if spec.get("other") else set())
    answers = answer_path(folder, spec)
    lock = threading.Lock()

    def load():
        return json.loads(answers.read_text()) if answers.exists() else {}

    class Handler(BaseHTTPRequestHandler):
        def reply(self, code, body=b"", kind="text/plain", **extra):
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("Referrer-Policy", "no-referrer")
            for key, value in extra.items():
                self.send_header(key.replace("_", "-"), value)
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(body)

        def refuse(self, text):
            body = (
                "<meta name=viewport content='width=device-width'>"
                f"<p style='font:20px system-ui;padding:24px'>{text}</p>"
            )
            self.reply(404, body.encode(), "text/html; charset=utf-8")

        def do_GET(self):
            path = self.path.split("?")[0]
            if self.client_address[0] not in allowed:
                return self.refuse("This device is not on the allowed list.")
            # Chat apps often drop the final slash.
            if path == f"/{token}":
                return self.reply(302, Location=f"/{token}/")
            if path == f"/{token}/":
                data = {k: spec.get(k) for k in ("title", "answers", "other")}
                data |= {"items": items, "saved": load()}
                text = json.dumps(data).replace("<", "\\u003c")
                page = PAGE.read_text().replace("__DATA__", text)
                return self.reply(200, page.encode(), "text/html; charset=utf-8")
            name = path.removeprefix(f"/{token}/")
            if name not in videos:
                return self.refuse(
                    "This link is incomplete. Copy the whole link again."
                )
            self.video((folder / "clips" / name).read_bytes())

        do_HEAD = do_GET

        def video(self, data):
            # Safari only plays video from servers that answer byte ranges.
            size = len(data)
            m = re.fullmatch(r"bytes=(\d*)-(\d*)", self.headers.get("Range", ""))
            if not m or m.groups() == ("", ""):
                return self.reply(200, data, "video/mp4", Accept_Ranges="bytes")
            a, b = m.groups()
            low = int(a) if a else max(0, size - int(b))
            high = min(int(b), size - 1) if a and b else size - 1
            if low > high:
                return self.reply(416, Content_Range=f"bytes */{size}")
            span = f"bytes {low}-{high}/{size}"
            part = data[low : high + 1]
            self.reply(
                206, part, "video/mp4", Accept_Ranges="bytes", Content_Range=span
            )

        def do_POST(self):
            size = int(self.headers.get("Content-Length") or 0)
            known = self.client_address[0] in allowed
            if not known or self.path != f"/{token}/save" or not 0 < size < 5000:
                return self.reply(404)
            try:
                data = json.loads(self.rfile.read(size))
                valid = (
                    data["id"] in names
                    and data.get("answer") in (None, *spec["answers"])
                    and isinstance(data.get("note", ""), str)
                )
            except (ValueError, KeyError, TypeError):
                valid = False
            if not valid:
                return self.reply(400)
            with lock:
                saved = load()
                row = {k: data[k] for k in ("answer", "note") if data.get(k)}
                saved[data["id"]] = row
                answers.parent.mkdir(parents=True, exist_ok=True)
                partial = answers.with_suffix(".tmp")
                partial.write_text(json.dumps(saved, indent=2, ensure_ascii=False))
                partial.rename(answers)
            self.reply(200, b"ok")

        def log_message(self, form, *args):
            line = (form % args).replace(token, "LINK")
            print(time.strftime("%H:%M:%S"), self.client_address[0], line, flush=True)

    return Handler


def answer_path(folder, spec):
    return Path(spec["save_to"]) if spec.get("save_to") else folder / "answers.json"


def serve(folder, host, port, allowed):
    # The default looks up the host name, which can stall for a long time.
    socket.getfqdn = lambda *_: "local"
    token = os.environ["REVIEW_TOKEN"]
    server = ThreadingHTTPServer((host, port), handler(folder, token, allowed))
    timer = threading.Timer(HOURS * 3600, server.shutdown)
    timer.daemon = True
    timer.start()
    server.serve_forever()


def tailscale():
    tool = shutil.which("tailscale") or TAILSCALE
    text = subprocess.run(
        [tool, "status", "--json"], capture_output=True, text=True, check=True
    ).stdout
    data = json.loads(text)
    first = lambda peer: next(ip for ip in peer["TailscaleIPs"] if "." in ip)
    mine = data["Self"]["UserID"]
    phones = {
        first(p)
        for p in (data.get("Peer") or {}).values()
        if p["OS"] == "iOS" and p["UserID"] == mine
    }
    return first(data["Self"]), phones


def running(folder):
    """Return the saved state if its server is still this review's server."""
    path = folder / "server.json"
    if not path.exists():
        return None
    state = json.loads(path.read_text())
    command = subprocess.run(
        ["ps", "-p", str(state["pid"]), "-o", "command="],
        capture_output=True,
        text=True,
        check=False,
    ).stdout
    return state if "review.py serve" in command else None


def start(folder, host, port, extra):
    if state := running(folder):
        return print(state["url"])
    if not (folder / "clips.json").exists():
        raise SystemExit("Cut the clips first")
    phones = set()
    if host is None:
        host, phones = tailscale()
    allowed = sorted({host, *phones, *extra})
    token = secrets.token_urlsafe(9)
    with (folder / "server.log").open("w") as log:
        process = subprocess.Popen(
            [
                *(sys.executable, __file__, "serve", str(folder)),
                *("--host", host, "--port", str(port)),
                *(z for ip in allowed for z in ("--allow", ip)),
            ],
            stdout=log,
            stderr=log,
            stdin=subprocess.DEVNULL,
            start_new_session=True,
            env=os.environ | {"REVIEW_TOKEN": token},
        )
    url = f"http://{host}:{port}/{token}"
    first = json.loads((folder / "clips.json").read_text())[0]
    for _ in range(40):
        time.sleep(0.25)
        try:
            urllib.request.urlopen(url, timeout=5).read()
            urllib.request.urlopen(f"{url}/{first['id']}-wide.mp4", timeout=5).read()
            break
        except OSError:
            if process.poll() is not None:
                break
    else:
        process.terminate()
    if process.poll() is not None:
        raise SystemExit(
            "The page did not start:\n" + (folder / "server.log").read_text()
        )
    state = {"pid": process.pid, "url": url}
    (folder / "server.json").write_text(json.dumps(state) + "\n")
    if shutil.which("caffeinate"):
        # Keep the Mac awake for as long as the page is up.
        subprocess.Popen(
            ["caffeinate", "-i", "-w", str(process.pid)], start_new_session=True
        )
    print(url)
    print(f"{len(allowed) - 1} other devices can open it")


def stop(folder):
    if state := running(folder):
        os.kill(state["pid"], signal.SIGTERM)
    (folder / "server.json").unlink(missing_ok=True)
    print("The page is off")


def show(folder):
    spec = read_spec(folder)
    path = answer_path(folder, spec)
    saved = json.loads(path.read_text()) if path.exists() else {}
    for z in spec["items"]:
        row = saved.get(z["id"], {})
        note = f" · {row['note']}" if row.get("note") else ""
        print(f"{z['title']}: {row.get('answer', 'not answered')}{note}")
    if saved.get("other", {}).get("note"):
        print("Other:", saved["other"]["note"])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["cut", "start", "answers", "stop", "serve"])
    p.add_argument("folder", type=Path)
    p.add_argument("--host", help="Address to use instead of the Tailscale address")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--allow", action="append", default=[], metavar="IP")
    a = p.parse_args()
    if a.action == "cut":
        cut(a.folder)
    elif a.action == "start":
        start(a.folder, a.host, a.port, a.allow)
    elif a.action == "serve":
        serve(a.folder, a.host, a.port, set(a.allow))
    elif a.action == "answers":
        show(a.folder)
    else:
        stop(a.folder)


if __name__ == "__main__":
    main()
