import subprocess
import tempfile
import unittest
from pathlib import Path

from tools.inventory import clips, probe


class InventoryTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def test_nested_clips(self):
        folder = self.root / "front"
        folder.mkdir()
        for name in ("a.MP4", "b.mov", "._a.MP4", "notes.txt"):
            (folder / name).touch()
        (folder / "alias.mp4").symlink_to(folder / "a.MP4")
        self.assertEqual(clips(self.root), [folder / "a.MP4", folder / "b.mov"])

    def test_bad_clip(self):
        path = self.root / "broken.mp4"
        path.write_bytes(b"invalid")
        with self.assertRaises(ValueError):
            probe(path)

    def test_local_video(self):
        path = self.root / "test clip.MP4"
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                "color=size=320x180:rate=15:duration=1",
                "-c:v",
                "mpeg4",
                str(path),
            ],
            check=True,
        )
        original = path.read_bytes()
        info = probe(path)
        self.assertEqual((info["width"], info["height"]), (320, 180))
        self.assertEqual(info["avg_frame_rate"], "15/1")
        self.assertEqual(path.read_bytes(), original)
