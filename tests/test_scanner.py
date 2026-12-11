"""Unit tests for main.py. Run from the project root:  python -m unittest -v

Reference: Python documentation, "unittest".
Parts of this code were written with help from Claude (Anthropic AI assistant).
"""
import sys
import unittest
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import main as scanner  # noqa: E402


def tilted_page():
    """A white page on a dark desk with known corners (TL, TR, BL, BR)."""
    img = np.full((800, 600, 3), 40, np.uint8)
    corners = np.float32([[150, 120], [470, 160], [110, 680], [500, 640]])
    cv2.fillConvexPoly(img, corners[[0, 1, 3, 2]].astype(np.int32), (235, 235, 235))
    cv2.putText(img, "TOTAL 9.00", (200, 400), cv2.FONT_HERSHEY_SIMPLEX, 1, (20, 20, 20), 2)
    return img, corners


class ScannerTests(unittest.TestCase):
    def test_order_corners(self):
        shuffled = np.float32([[500, 640], [150, 120], [110, 680], [470, 160]])
        expected = np.float32([[150, 120], [470, 160], [110, 680], [500, 640]])
        np.testing.assert_array_equal(scanner.order_corners(shuffled), expected)

    def test_preprocess_shapes(self):
        img, _ = tilted_page()
        for out in scanner.preprocess(img):
            self.assertEqual(out.shape, img.shape[:2])

    def test_find_document(self):
        img, corners = tilted_page()
        found = scanner.find_document(scanner.preprocess(img)[3])
        self.assertIsNotNone(found)
        self.assertLess(np.abs(found - corners).max(), 8)   # within a few pixels

    def test_no_page(self):
        empty = np.full((400, 300, 3), 40, np.uint8)
        self.assertIsNone(scanner.find_document(scanner.preprocess(empty)[3]))
        self.assertEqual(scanner.scan(empty), (None, None, None))

    def test_warp_size_from_sides(self):
        img, corners = tilted_page()
        page = scanner.warp(img, corners)
        h, w = page.shape[:2]
        trim = 2 * int(scanner.TRIM * 390)          # a thin strip is cut from each side
        self.assertAlmostEqual(w, 390 - trim, delta=3)   # longer of top and bottom side
        self.assertAlmostEqual(h, 560 - trim, delta=3)   # longer of left and right side

    def test_scan_is_portrait(self):
        img, _ = tilted_page()
        sideways = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)   # photo taken sideways
        _, page, bw = scanner.scan(sideways)
        self.assertGreater(page.shape[0], page.shape[1])     # taller than wide
        self.assertEqual(page.shape[:2], bw.shape[:2])

    def test_black_white_is_binary(self):
        img, corners = tilted_page()
        bw = scanner.black_white(scanner.warp(img, corners))
        self.assertTrue(set(np.unique(bw)) <= {0, 255})


if __name__ == "__main__":
    unittest.main()
