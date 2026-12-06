#!/usr/bin/env python3
"""Bead Pattern Generator — turn a pixel image into a fuse-bead (perler) pattern.

Reads an image, resizes it to a bead grid, matches every pixel to the
nearest colour in a bead palette using CIE L*a*b* perceptual distance,
and writes out:

- ``chart.png``   — one cell per bead, labelled with the bead code
- ``preview.png`` — what the finished piece looks like
- ``bead_counts.csv`` — how many beads of each colour to buy

Palettes
--------
The default palette is the MARD 221-colour set (5 mm midi beads,
``palettes/mard221.csv``). The ``--palette`` option can point at a
smaller curated palette instead, e.g. ``palettes/final-8.json`` —
the 8 colours used for the bundled Halloween pumpkin example.

No bead-brand data is bundled beyond the colour table itself; the
MARD table is the community colour list also used by beadpatternlab
and bitbead.

Usage
-----
From an image::

    python beadgen.py photo.png --width 32 --height 32 --out my-pattern

From an already-quantised grid (a ``.npy`` array or a ``.csv`` table of
palette indices, ``-1`` = empty cell), e.g. to re-render a saved pattern::

    python beadgen.py --from-grid examples/pumpkin/pumpkin_grid_24x26.csv \
        --palette palettes/final-8.json --out examples/pumpkin/rendered

Dependencies: numpy, Pillow.  ``pip install -r requirements.txt``
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

# ---------------------------------------------------------------------------
# Colour science: sRGB -> CIE XYZ -> CIE L*a*b*, then plain Delta E (CIE76).
# Implemented here rather than pulled in as a dependency so the tool stays
# a single file with only numpy + Pillow.
# ---------------------------------------------------------------------------


def _srgb_to_linear(c: np.ndarray) -> np.ndarray:
    c = c / 255.0
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def rgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    """Convert an (..., 3) uint8 RGB array to CIE L*a*b* (D65)."""
    rgb = np.asarray(rgb, dtype=np.float64)
    lin = _srgb_to_linear(rgb)
    # sRGB D65 matrix.
    x = lin[..., 0] * 0.4124 + lin[..., 1] * 0.3576 + lin[..., 2] * 0.1805
    y = lin[..., 0] * 0.2126 + lin[..., 1] * 0.7152 + lin[..., 2] * 0.0722
    z = lin[..., 0] * 0.0193 + lin[..., 1] * 0.1192 + lin[..., 2] * 0.9505
    # D65 white point.
    x, y, z = x / 0.95047, y / 1.0, z / 1.08883

    def f(t: np.ndarray) -> np.ndarray:
        return np.where(t > 0.008856, np.cbrt(t), 7.787 * t + 16.0 / 116.0)

    fx, fy, fz = f(x), f(y), f(z)
    lab = np.stack([116.0 * fy - 16.0, 500.0 * (fx - fy), 200.0 * (fy - fz)], axis=-1)
    return lab


# ---------------------------------------------------------------------------
# Palettes
# ---------------------------------------------------------------------------


def hex_to_rgb(hex_code: str) -> tuple[int, int, int]:
    h = hex_code.lstrip("#")
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)


def load_palette(path: Path) -> list[dict]:
    """Load a palette from .json ([{code, hex, name?}]) or .csv (MARD table)."""
    if path.suffix.lower() == ".json":
        with open(path, encoding="utf-8") as fh:
            palette = json.load(fh)
        return [
            {
                "code": entry["code"],
                "hex": entry["hex"].upper(),
                "name": entry.get("name", entry["code"]),
                "rgb": hex_to_rgb(entry["hex"]),
            }
            for entry in palette
        ]
    if path.suffix.lower() == ".csv":
        palette = []
        with open(path, encoding="utf-8-sig", newline="") as fh:
            for row in csv.DictReader(fh):
                code = (row.get("code") or row.get("MARD色号") or "").strip()
                hex_code = (row.get("hex") or row.get("HEX") or "").strip()
                if not code or not hex_code:
                    continue
                palette.append(
                    {
                        "code": code,
                        "hex": hex_code.upper(),
                        "name": (row.get("name") or code).strip(),
                        "rgb": hex_to_rgb(hex_code),
                    }
                )
        return palette
    raise ValueError(f"Unsupported palette file: {path}")


def load_grid(path: Path) -> np.ndarray:
    """Load a saved grid of palette indices from .npy or .csv (-1 = empty)."""
    if path.suffix.lower() == ".csv":
        return np.atleast_2d(np.loadtxt(path, delimiter=",", dtype=np.int64))
    return np.load(path)


def nearest_palette_index(lab_pixels: np.ndarray, lab_palette: np.ndarray) -> np.ndarray:
    """Return, for each pixel Lab value, the index of the closest palette colour."""
    # Chunked so a big image does not blow up memory: (chunk, palette) distances.
    out = np.empty(lab_pixels.shape[0], dtype=np.int64)
    for start in range(0, lab_pixels.shape[0], 65536):
        chunk = lab_pixels[start : start + 65536]
        dist = ((chunk[:, None, :] - lab_palette[None, :, :]) ** 2).sum(axis=2)
        out[start : start + 65536] = dist.argmin(axis=1)
    return out


# ---------------------------------------------------------------------------
# Grid generation
# ---------------------------------------------------------------------------


def image_to_grid(image_path: Path, width: int, height: int, palette: list[dict]) -> np.ndarray:
    """Resize an image to width x height beads and quantise it to the palette.

    Pure black stays pure black when black is in the palette: outlines in
    pixel art are usually meant to be outlines, not "very dark grey", so
    near-black pixels snap to the darkest palette colour instead of
    landing on a grey by Lab distance alone.
    """
    img = Image.open(image_path).convert("RGBA")
    background = Image.new("RGBA", img.size, (255, 255, 255, 255))
    img = Image.alpha_composite(background, img).convert("RGB")
    img = img.resize((width, height), Image.LANCZOS)
    pixels = np.asarray(img, dtype=np.uint8).reshape(-1, 3)

    lab_palette = rgb_to_lab(np.array([c["rgb"] for c in palette], dtype=np.uint8))
    grid = nearest_palette_index(rgb_to_lab(pixels), lab_palette).reshape(height, width)

    # Outline rule: pixels darker than RGB 24 snap to the darkest colour.
    dark = (pixels.max(axis=1) < 24).reshape(height, width)
    if dark.any():
        darkest = int(np.argmin([sum(c["rgb"]) for c in palette]))
        grid[dark] = darkest
    return grid


def count_beads(grid: np.ndarray, palette: list[dict]) -> list[dict]:
    """Count beads per colour. ``-1`` cells are empty and not counted."""
    counts: list[dict] = []
    for idx, colour in enumerate(palette):
        n = int((grid == idx).sum())
        counts.append({**colour, "count": n})
    return counts


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for candidate in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ):
        if Path(candidate).exists():
            return ImageFont.truetype(candidate, size)
    return ImageFont.load_default()


def _text_colour(rgb: tuple[int, int, int]) -> tuple[int, int, int]:
    # White label on dark beads, black label on light beads.
    luminance = 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]
    return (255, 255, 255) if luminance < 140 else (0, 0, 0)


def render_chart(grid: np.ndarray, palette: list[dict], cell: int = 48) -> Image.Image:
    """One labelled cell per bead; empty cells stay white with a faint border."""
    height, width = grid.shape
    img = Image.new("RGB", (width * cell, height * cell), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    font = _load_font(max(10, cell // 3))
    for y in range(height):
        for x in range(width):
            idx = int(grid[y, x])
            x0, y0 = x * cell, y * cell
            if idx < 0:
                draw.rectangle([x0, y0, x0 + cell - 1, y0 + cell - 1], outline=(220, 220, 220))
                continue
            colour = palette[idx]
            draw.rectangle(
                [x0, y0, x0 + cell - 1, y0 + cell - 1],
                fill=colour["rgb"],
                outline=(0, 0, 0),
            )
            label = colour["code"]
            bbox = draw.textbbox((0, 0), label, font=font)
            tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
            draw.text(
                (x0 + (cell - tw) / 2 - bbox[0], y0 + (cell - th) / 2 - bbox[1]),
                label,
                font=font,
                fill=_text_colour(colour["rgb"]),
            )
    return img


def render_preview(grid: np.ndarray, palette: list[dict], scale: int = 16) -> Image.Image:
    """What the finished piece looks like — beads as flat colour blocks."""
    height, width = grid.shape
    canvas = np.full((height, width, 3), 255, dtype=np.uint8)
    for idx, colour in enumerate(palette):
        canvas[grid == idx] = colour["rgb"]
    img = Image.fromarray(canvas, "RGB")
    return img.resize((width * scale, height * scale), Image.NEAREST)


def write_outputs(grid: np.ndarray, palette: list[dict], out_dir: Path) -> dict:
    """Write chart.png, preview.png and bead_counts.csv; return the counts."""
    out_dir.mkdir(parents=True, exist_ok=True)
    counts = count_beads(grid, palette)
    render_chart(grid, palette).save(out_dir / "chart.png")
    render_preview(grid, palette).save(out_dir / "preview.png")
    with open(out_dir / "bead_counts.csv", "w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["code", "name", "hex", "count"])
        for row in counts:
            writer.writerow([row["code"], row["name"], row["hex"], row["count"]])
    np.save(out_dir / "grid.npy", grid)
    np.savetxt(out_dir / "grid.csv", grid, fmt="%d", delimiter=",")
    return {"counts": counts, "total": sum(r["count"] for r in counts)}


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Turn a pixel image into a fuse-bead pattern.")
    parser.add_argument("image", nargs="?", help="Input image (omit with --from-grid).")
    parser.add_argument("--from-grid", type=Path, help="Re-render a saved grid (.npy or .csv) instead.")
    parser.add_argument("--width", type=int, default=32, help="Beads across (default 32).")
    parser.add_argument("--height", type=int, default=32, help="Beads down (default 32).")
    parser.add_argument("--palette", type=Path, default=Path("palettes/mard221.csv"))
    parser.add_argument("--out", type=Path, required=True, help="Output directory.")
    args = parser.parse_args(argv)

    palette = load_palette(args.palette)
    if args.from_grid:
        grid = load_grid(args.from_grid)
    else:
        if not args.image:
            parser.error("give an image, or --from-grid <grid>")
        grid = image_to_grid(Path(args.image), args.width, args.height, palette)

    result = write_outputs(grid, palette, args.out)
    print(f"grid: {grid.shape[1]}x{grid.shape[0]}  total beads: {result['total']}")
    for row in result["counts"]:
        if row["count"]:
            print(f"  {row['code']:>5}  {row['name']:<12} {row['hex']}  x{row['count']}")
    print(f"wrote: {args.out}/chart.png, preview.png, bead_counts.csv, grid.npy, grid.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
