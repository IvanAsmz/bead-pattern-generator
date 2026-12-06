"""Regression tests: saved grids must reproduce their published bead counts."""

from pathlib import Path

import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from beadgen import count_beads, load_grid, load_palette

ROOT = Path(__file__).resolve().parent.parent
PALETTE = load_palette(ROOT / "palettes" / "final-8.json")


def test_pumpkin_counts():
    grid = load_grid(ROOT / "examples" / "pumpkin" / "pumpkin_grid_24x26.csv")
    assert grid.shape == (26, 24)
    counts = {row["code"]: row["count"] for row in count_beads(grid, PALETTE)}
    assert counts == {
        "H2": 0, "H7": 101, "E4": 0, "E19": 0,
        "A8": 9, "G5": 198, "H5": 6, "H20": 3,
    }
    assert sum(counts.values()) == 317


def test_image_to_grid_quantises_cleanly():
    # Synthetic 4-quadrant image in palette colours: each quadrant must
    # land on exactly its own colour, with the last (taller) quadrant
    # accounting for 24 x 8 = 192 beads.
    from PIL import Image

    from beadgen import image_to_grid

    cols = [(0xFE, 0xFF, 0xFF), (0, 0, 0), (0xE8, 0x64, 0x9E), (0xFF, 0xDA, 0x45)]
    img = np.zeros((26, 24, 3), dtype=np.uint8)
    for i, colour in enumerate(cols):
        img[i * 6 : (i + 1) * 6 if i < 3 else 26, :] = colour
    path = ROOT / "examples" / "pumpkin" / "_test4.png"
    Image.fromarray(img).save(path)
    try:
        grid = image_to_grid(path, 24, 26, PALETTE)
    finally:
        path.unlink(missing_ok=True)
    counts = {row["code"]: row["count"] for row in count_beads(grid, PALETTE)}
    assert counts["H2"] == 144 and counts["H7"] == 144
    assert counts["E4"] == 144 and counts["A8"] == 192
    assert sum(counts.values()) == 624


if __name__ == "__main__":
    test_pumpkin_counts()
    test_image_to_grid_quantises_cleanly()
    print("all tests passed")
