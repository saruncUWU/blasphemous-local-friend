from __future__ import annotations

import unittest

from capture.change import frame_change_score, significant_change
from capture.foreground import title_matches
from capture.screenshot import (
    CaptureError,
    load_image,
    resize_to_max_side,
    save_image,
)
from tests.helpers import TempDirTestCase, solid_image


class CaptureTests(TempDirTestCase):
    def test_load_image_converts_to_rgb_and_save_round_trips(self) -> None:
        rgba = self.tmp_path / "rgba.png"
        from PIL import Image

        Image.new("RGBA", (24, 12), (10, 20, 30, 128)).save(rgba)
        loaded = load_image(rgba)
        self.assertEqual(loaded.mode, "RGB")
        self.assertEqual(loaded.size, (24, 12))

        saved = save_image(loaded, self.tmp_path / "out" / "copy.png")
        self.assertTrue(saved.is_file())
        self.assertEqual(load_image(saved).size, (24, 12))

    def test_load_image_rejects_missing_and_broken_files(self) -> None:
        with self.assertRaises(CaptureError):
            load_image(self.tmp_path / "missing.png")
        broken = self.tmp_path / "broken.png"
        broken.write_text("not an image", encoding="utf-8")
        with self.assertRaises(CaptureError):
            load_image(broken)

    def test_resize_shrinks_without_upscaling(self) -> None:
        image = solid_image((400, 200))
        resized = resize_to_max_side(image, 200)
        self.assertEqual(resized.size, (200, 100))
        unchanged = resize_to_max_side(image, 1000)
        self.assertEqual(unchanged.size, (400, 200))
        self.assertIsNot(unchanged, image)

    def test_change_score_identical_and_opposite(self) -> None:
        black = solid_image(color=(0, 0, 0))
        white = solid_image(color=(255, 255, 255))
        self.assertEqual(frame_change_score(black, black.copy()), 0.0)
        self.assertAlmostEqual(frame_change_score(black, white), 1.0, places=3)
        self.assertTrue(significant_change(black, white, threshold=0.08))
        self.assertFalse(significant_change(black, black.copy(), threshold=0.08))
        with self.assertRaises(ValueError):
            frame_change_score(None, black)  # type: ignore[arg-type]

    def test_title_matching_is_case_insensitive_substring(self) -> None:
        self.assertTrue(title_matches("Blasphemous 2", "blasphemous"))
        self.assertTrue(title_matches("BLASPHEMOUS II", "Blasphemous"))
        self.assertFalse(title_matches("Notepad", "Blasphemous"))
        self.assertFalse(title_matches("Blasphemous 2", "   "))


if __name__ == "__main__":
    unittest.main()
