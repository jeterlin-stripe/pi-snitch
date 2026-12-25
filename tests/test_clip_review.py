import importlib.util
import json
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import cv2 as cv
import numpy as np
import pytest

SCRIPT = Path(".claude/skills/clip-review/scripts/review.py")
found = importlib.util.spec_from_file_location("clip_review", SCRIPT)
review = importlib.util.module_from_spec(found)
found.loader.exec_module(review)


@pytest.fixture
def folder(tmp_path):
    """A dark block drives right across a gray road for six seconds."""
    video = tmp_path / "drive.mp4"
    writer = cv.VideoWriter(str(video), cv.VideoWriter_fourcc(*"mp4v"), 20, (640, 360))
    rows = []
    for i in range(120):
        frame = np.full((360, 640, 3), 90, np.uint8)
        x = 40 + 4 * i
        cv.rectangle(frame, (x, 200), (x + 60, 250), (20, 20, 20), -1)
        writer.write(frame)
        if i % 2 == 0:
            rows.append(json.dumps([i / 20, [[x, 200, x + 60, 250, 7, 0.9, 2]]]))
    writer.release()
    (tmp_path / "tracks.jsonl").write_text("\n".join(rows) + "\n")
    span = {"video": str(video), "start": 3, "end": 3.2, "before": 2, "after": 1}
    car = {"tracks": str(tmp_path / "tracks.jsonl"), "track_ids": [7]}
    spec = {
        "title": "Fictional </script> drive",
        "other": "Anything else?",
        "items": [
            {"id": "a", "title": "1. Car", "question": "Over the line?", **span, **car},
            {"id": "b", "title": "2. Road", "question": "Anything here?", **span},
        ],
    }
    (tmp_path / "spec.json").write_text(json.dumps(spec))
    return tmp_path


def picture(path, t):
    video = cv.VideoCapture(str(path))
    video.set(cv.CAP_PROP_POS_MSEC, t * 1000)
    return video.read()[1].astype(int)


def yellow(frame):
    b, g, r = frame.transpose(2, 0, 1)
    return ((r > 200) & (g > 150) & (b < 120)).sum()


def test_clips_mark_the_car_at_the_moment(folder):
    review.cut(folder)
    clips = json.loads((folder / "clips.json").read_text())
    assert [z["views"] for z in clips] == [["wide", "close"], ["wide"]]
    assert clips[0]["at"] == 2
    wide = folder / "clips" / "a-wide.mp4"
    assert yellow(picture(wide, 2.1)) > 500 and yellow(picture(wide, 1)) < 50
    assert yellow(picture(folder / "clips" / "b-wide.mp4", 2.1)) < 50
    # The close-up keeps the car in view and larger than in the whole view.
    dark = lambda f: (f.max(axis=2) < 45).mean()
    close = picture(folder / "clips" / "a-close.mp4", 2.1)
    assert dark(close) > 3 * dark(picture(wide, 2.1))


@pytest.mark.parametrize(
    "change,message",
    [
        ({"id": "../x"}, "letters"),
        ({"id": "b"}, "own id"),
        ({"start": 5}, "before end"),
        ({"track_ids": []}, "both"),
        ({"video": "missing.mp4"}, "not found"),
    ],
)
def test_bad_specs(folder, change, message):
    spec = json.loads((folder / "spec.json").read_text())
    spec["items"][0].update(change)
    (folder / "spec.json").write_text(json.dumps(spec))
    with pytest.raises(SystemExit, match=message):
        review.read_spec(folder)


def test_page_answers_and_limits(folder, capsys):
    items = [
        {"id": z, "title": z, "question": "?", "at": 0, "views": ["wide"]} for z in "ab"
    ]
    (folder / "clips.json").write_text(json.dumps(items))
    (folder / "clips").mkdir()
    (folder / "clips" / "a-wide.mp4").write_bytes(bytes(range(100)))
    allowed = {"127.0.0.1"}
    try:
        server = ThreadingHTTPServer(
            ("127.0.0.1", 0), review.handler(folder, "tok", allowed)
        )
    except PermissionError:
        pytest.skip("Local connections are blocked")
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_port}"

    def ask(path, data=None, **headers):
        body = json.dumps(data).encode() if data else None
        request = urllib.request.Request(base + path, body, headers)
        try:
            with urllib.request.urlopen(request) as r:
                return r.status, r.read()
        except urllib.error.HTTPError as e:
            return e.code, e.read()

    try:
        # A link that lost its final slash still opens the page.
        code, page = ask("/tok")
        assert code == 200 and b"Fictional \\u003c/script>" in page
        assert ask("/tok/a-wide.mp4", Range="bytes=10-19") == (
            206,
            bytes(range(10, 20)),
        )
        assert ask("/tok/a-wide.mp4", Range="bytes=500-")[0] == 416
        for path in ("/", "/wrong/", "/tok/spec.json", "/tok/../spec.json"):
            code, body = ask(path)
            assert code == 404 and b"Copy the whole link" in body
        answer = {"id": "a", "answer": "Nothing", "note": "停在路邊"}
        assert ask("/tok/save", answer)[0] == 200
        assert ask("/tok/save", {"id": "other", "note": "none"})[0] == 200
        for bad in ({"id": "zz"}, {"id": "a", "answer": "Maybe"}, {"note": "x"}):
            assert ask("/tok/save", bad)[0] == 400
        assert ask("/wrong/save", answer)[0] == 404
        assert "停在路邊" in ask("/tok/")[1].decode().encode().decode("unicode_escape")
        allowed.clear()
        assert b"not on the allowed list" in ask("/tok/")[1]
        assert ask("/tok/save", answer)[0] == 404
    finally:
        server.shutdown()
        server.server_close()
    capsys.readouterr()
    review.show(folder)
    text = capsys.readouterr().out
    assert "1. Car: Nothing · 停在路邊" in text and "2. Road: not answered" in text
