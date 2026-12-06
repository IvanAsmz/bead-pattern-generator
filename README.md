# Bead Pattern Generator

Turn a pixel image into a fuse-bead (perler / Hama) pattern: a labelled
chart you can follow bead by bead, a preview of the finished piece, and
an exact shopping list of how many beads of each colour you need.

```bash
pip install -r requirements.txt
python beadgen.py --from-grid examples/pumpkin/pumpkin_grid_24x26.csv \
    --palette palettes/final-8.json --out my-pattern
# -> my-pattern/chart.png, preview.png, bead_counts.csv, grid.csv
```

From a new image instead:

```bash
python beadgen.py my-image.png --width 24 --height 26 \
    --palette palettes/final-8.json --out my-pattern
```

## How it works

1. **Resize** the image to the bead grid (LANCZOS, so small details
   survive better than nearest-neighbour downsampling).
2. **Match every pixel to the nearest bead colour** in CIE L\*a\*b*
   space — perceptual distance, not raw RGB distance, so pinks don't
   collapse into reds and greys don't drift blue.
3. **Keep outlines black.** Pixels darker than RGB 24 snap to the
   darkest colour in the palette, because in pixel art an outline is
   meant to be an outline.
4. **Render** a chart (one cell per bead, labelled with the bead code),
   a preview, and a bead-count CSV.

## Palettes

| File | Colours | Notes |
| --- | --- | --- |
| `palettes/mard221.csv` | 221 | Full MARD 5 mm midi set (default) |
| `palettes/final-8.json` | 8 | Curated set: white, black, hot pink, light pink, yellow, gold, dark gray, gray |

Any palette can be swapped in as JSON (`[{code, hex, name}]`) or as a
CSV in the MARD table format. Re-running with a different palette
re-quantises the same image — no rework needed.

## Example: Halloween pumpkin

An original 24×26 design, made with the 8-colour palette. 317 beads:

| Colour | Code | Beads |
| --- | --- | --- |
| Black | H7 | 101 |
| Gold | G5 | 198 |
| Yellow | A8 | 9 |
| Dark Gray | H5 | 6 |
| Gray | H20 | 3 |

Re-render it from the saved grid (no source image needed):

```bash
python beadgen.py --from-grid examples/pumpkin/pumpkin_grid_24x26.csv \
    --palette palettes/final-8.json --out examples/pumpkin/rendered
```

The counts above are verified by the test suite — see `tests/`.

## Tests

```bash
python tests/test_beadgen.py   # no extra dependencies; also pytest-compatible
```

The tests re-render the saved pumpkin grid and check the bead counts
come out exactly as published (317 beads), and check a synthetic
four-colour image quantises onto exactly its own colours.

## License

MIT. The MARD colour table is the community colour list; the code and
the pumpkin example are original work.
