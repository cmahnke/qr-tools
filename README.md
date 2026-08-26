QR-code tools
=============

# Dithered QR Code Generator

A Python implementation of [dithered QR codes](https://www.andrewt.net/dithered-qr-codes/wtf/):
QR codes with an image error-diffusion dithered into the unused space
around the data modules. Accepts raster images (PNG/JPEG) and SVG files,
can preserve the source colours in a scannability-safe way, and writes
PNG, JPEG, SVG or ASCII art.

    pip install -e ".[svg]"
    dithered-qr "https://example.com" -i photo.svg --keep-color -o qr.png

Also available as a module (`python -m dithered_qr`) or library
(`from dithered_qr import generate_dithered_qr`).

Full documentation: [docs/dithered-qr.md](docs/dithered-qr.md)


# QR Stencil Splitter

A command-line tool that converts a QR code into a set of physical stencil
layers as SVG files. Each layer can be cut from a sheet of stencil material
and applied independently. When all layers are applied on top of each other
in sequence, the result is a complete, readable QR code.


## Background

Cutting a QR code as a single stencil is impractical because many of the
white (uncut) areas are fully enclosed by dark (cut) areas and would fall
out of the material as disconnected islands.

The tool solves this by splitting the QR code into multiple layers:

- **Circle mode** — every dark module becomes an independent circular hole.
  Because each circle is fully surrounded by material, no islands can form
  and a single stencil layer is always sufficient.

- **Square mode** — dark modules are merged into rectangular runs to
  minimise the number of individual cuts:
  - Layer 1 covers modules best described by horizontal runs.
  - Layer 2 covers modules best described by vertical runs.
  - Layer 3 (if needed) covers a minimal set of bridge pixels whose purpose
    is to ensure that no layer contains disconnected islands of material.

Each layer is guaranteed to be a single connected piece of material.
The union of all layers exactly reproduces the original QR code.


## Requirements

- Python 3.10 or later
- `qrcode`
- `numpy`
- `scipy`

Optional, required only for PDF output:

- `reportlab`
- `svglib`

Install all dependencies:

    pip install -r requirements.txt


## Usage

    python qr_stencil_splitter.py [CONTENT] [OPTIONS]

### Arguments

| Argument | Description | Default |
|---|---|---|
| `CONTENT` | Text or URL to encode | `https://projektemacher.org/` |
| `--prefix PREFIX` | Filename prefix for output SVG files | `qr_stencil` |
| `--shape {square,circle}` | Cut shape of each module | `square` |
| `--module-size MM` | Physical size of one module in millimetres | `6` |
| `--ec {L,M,Q,H}` | QR error-correction level | `L` |
| `-o FILE` | Write all layers as pages into a single PDF file | — |

### Error-correction levels

| Level | Data recovery capacity | Effect |
|---|---|---|
| `L` | ~7 % | Smallest QR code |
| `M` | ~15 % | |
| `Q` | ~25 % | |
| `H` | ~30 % | Largest QR code, most robust |

Higher levels produce a larger QR matrix (more modules) and therefore more
cuts, but make the printed stencil more robust against minor damage or
misalignment.

### Examples

Generate stencils for the default URL:

    python qr_stencil_splitter.py

Generate stencils for a custom URL:

    python qr_stencil_splitter.py "https://example.com"

Custom prefix, circular modules, 4 mm diameter:

    python qr_stencil_splitter.py "https://example.com" \
        --prefix my_qr --shape circle --module-size 4

Square modules, 8 mm side, high error correction, PDF output:

    python qr_stencil_splitter.py "https://example.com" \
        --module-size 8 --ec H -o stencil.pdf


## Output files

### Square mode

| File | Contents |
|---|---|
| `PREFIX_layer1_horizontal.svg` | Horizontal rectangular cuts |
| `PREFIX_layer2_vertical.svg` | Vertical rectangular cuts |
| `PREFIX_layer3_bridges.svg` | Bridge pixels (omitted if not needed) |

### Circle mode

| File | Contents |
|---|---|
| `PREFIX_circles.svg` | One circular hole per dark module |

### SVG conventions

- Grey background represents the physical stencil material.
- White shapes represent holes cut through the material.
- Red cross-hair marks in the corners are registration marks for
  aligning successive layers.
- A small info line at the bottom of each SVG shows the number of
  shapes and, in square mode, the number of cut strokes required.

### Physical dimensions

The `--module-size` argument sets the physical size of a single QR module:

- `--shape square` — side length of each module square in mm.
- `--shape circle` — diameter of each module circle in mm.

The total stencil size is calculated automatically:

    stencil size = module_size × number_of_modules + 2 × margin

The margin defaults to the larger of 3 mm and one module width.


## Stencil Application

### Square mode (2–3 layers)

1. Print or plot each SVG layer onto stencil material (e.g. mylar or card).
2. Cut out the white rectangles.
3. Align layer 1 over the target surface using the registration marks.
4. Apply paint or ink through the holes.
5. Allow to dry, then align and apply layer 2 in the same way.
6. Repeat for layer 3 if present.

### Circle mode (1 layer)

1. Print or plot the SVG onto stencil material.
2. Cut or punch out the white circles.
3. Align over the target surface using the registration marks.
4. Apply paint or ink through the holes.

The registration marks must be aligned precisely between layers.
A light table or pin registration system is recommended for square mode.


## Algorithm

### Module shape and layer count

In **circle mode** each dark module is rendered as an isolated circular
hole. Because circles of diameter ≤ module pitch never overlap, the
surrounding material remains fully connected without any bridges. One layer
is always sufficient.

In **square mode** adjacent dark modules are merged into rectangular runs
to reduce the total number of individual cuts. Merged rectangles can
however create enclosed white islands that would fall out of the material,
so the following steps are applied.

### Partitioning (square mode)

Each dark module is assigned to exactly one layer. No module is cut twice.
Two strategies are evaluated and the one producing fewer total cut strokes
is used:

- **run_length** — each module is assigned to the layer whose run direction
  (horizontal or vertical) is longer at that module's position.
- **rectangle_greed** — each module is assigned to the layer whose merged
  rectangle covering that module has the larger area.

### Bridge pixels (square mode)

After partitioning, each layer is checked for disconnected white islands
using 4-connected component labelling. If islands are found, a minimal set
of dark pixels is flipped to white (bridge pixels) to restore connectivity.
Bridge pixels are collected into layer 3 and merged horizontally.

The bridge search uses a BFS over dark pixels adjacent to each island,
terminating as soon as a dark pixel that borders the main white region is
found. This is repeated until all islands are resolved.

### Rectangle merging

- Layer 1 is merged horizontally: pixels are first grouped into horizontal
  runs, then extended downward as long as the full width remains available.
- Layer 2 is merged vertically: the symmetric process along columns.
- Layer 3 (bridges) is merged horizontally.

The number of cut strokes for a rectangle of height h and width w is
min(h, w) — one stroke per shorter dimension.
