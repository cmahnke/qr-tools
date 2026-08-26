import argparse
import io
import qrcode
import numpy as np
from numpy.typing import NDArray
from scipy import ndimage
from collections import deque
from dataclasses import dataclass
from typing import Literal

# optional PDF support
try:
    from reportlab.pdfgen import canvas
    from reportlab.lib.units import mm
    from svglib.svglib import svg2rlg
    from reportlab.graphics import renderPDF
    HAS_PDF = True
except ImportError:
    HAS_PDF = False


# --------------------------------------------------------------------------- #
# Rectangle merging                                                            #
# --------------------------------------------------------------------------- #

def merge_rects_horizontal(mat: NDArray[np.bool_]) -> list[tuple[int,int,int,int]]:
    rows, cols = mat.shape
    consumed   = np.zeros_like(mat, dtype=bool)
    rects      = []

    for r in range(rows):
        c = 0
        while c < cols:
            if mat[r, c] and not consumed[r, c]:
                start = c
                while c < cols and mat[r, c] and not consumed[r, c]:
                    c += 1
                run_w = c - start

                height = 1
                while r + height < rows:
                    row_ok = all(
                        mat[r + height, cc] and not consumed[r + height, cc]
                        for cc in range(start, start + run_w)
                    )
                    left_ok  = (start == 0) or (not mat[r + height, start - 1])
                    right_ok = (start + run_w == cols) or (not mat[r + height, start + run_w])
                    if row_ok and left_ok and right_ok:
                        height += 1
                    else:
                        break

                for dr in range(height):
                    for dc in range(run_w):
                        consumed[r + dr, start + dc] = True

                rects.append((r, start, height, run_w))
            else:
                c += 1

    return rects


def merge_rects_vertical(mat: NDArray[np.bool_]) -> list[tuple[int,int,int,int]]:
    rows, cols = mat.shape
    consumed   = np.zeros_like(mat, dtype=bool)
    rects      = []

    for c in range(cols):
        r = 0
        while r < rows:
            if mat[r, c] and not consumed[r, c]:
                start = r
                while r < rows and mat[r, c] and not consumed[r, c]:
                    r += 1
                run_h = r - start

                width = 1
                while c + width < cols:
                    col_ok = all(
                        mat[rr, c + width] and not consumed[rr, c + width]
                        for rr in range(start, start + run_h)
                    )
                    top_ok    = (start == 0) or (not mat[start - 1, c + width])
                    bottom_ok = (start + run_h == rows) or (not mat[start + run_h, c + width])
                    if col_ok and top_ok and bottom_ok:
                        width += 1
                    else:
                        break

                for dr in range(run_h):
                    for dc in range(width):
                        consumed[start + dr, c + dc] = True

                rects.append((start, c, run_h, width))
            else:
                r += 1

    return rects


def count_cuts(rects: list[tuple[int,int,int,int]]) -> int:
    return sum(min(h, w) for _, _, h, w in rects)


# --------------------------------------------------------------------------- #
# Connectivity                                                                 #
# --------------------------------------------------------------------------- #

def white_components(mat: NDArray[np.bool_]) -> tuple[NDArray[np.int_], int]:
    struct4    = ndimage.generate_binary_structure(2, 1)
    labeled, n = ndimage.label(~mat, structure=struct4)
    return labeled, int(n)


def find_islands(labeled: NDArray[np.int_], n: int) -> list[int]:
    if n <= 1:
        return []
    counts    = np.bincount(labeled.ravel())
    counts[0] = 0
    largest   = int(counts.argmax())
    return [i for i in range(1, n + 1) if i != largest]


def find_bridge_pixel(
    mat:         NDArray[np.bool_],
    island_mask: NDArray[np.bool_],
    rows:        int,
    cols:        int,
) -> tuple[int, int] | None:
    visited = set()
    queue   = deque()

    for r, c in zip(*np.where(island_mask)):
        for dr, dc in [(-1,0),(1,0),(0,-1),(0,1)]:
            nr, nc = r + dr, c + dc
            if 0 <= nr < rows and 0 <= nc < cols:
                if mat[nr, nc] and (nr, nc) not in visited:
                    visited.add((nr, nc))
                    queue.append((nr, nc))

    while queue:
        r, c = queue.popleft()
        for dr, dc in [(-1,0),(1,0),(0,-1),(0,1)]:
            nr, nc = r + dr, c + dc
            if 0 <= nr < rows and 0 <= nc < cols:
                if not mat[nr, nc] and not island_mask[nr, nc]:
                    assert mat[r, c], "Bridge pixel must be dark"
                    return (r, c)
        for dr, dc in [(-1,0),(1,0),(0,-1),(0,1)]:
            nr, nc = r + dr, c + dc
            if 0 <= nr < rows and 0 <= nc < cols:
                if mat[nr, nc] and (nr, nc) not in visited:
                    visited.add((nr, nc))
                    queue.append((nr, nc))
    return None


def compute_bridge_mask(mat: NDArray[np.bool_]) -> NDArray[np.bool_]:
    rows, cols  = mat.shape
    work        = mat.copy()
    bridge_mask = np.zeros_like(mat, dtype=bool)

    for _ in range(rows * cols):
        labeled, n = white_components(work)
        if n <= 1:
            break
        islands = find_islands(labeled, n)
        if not islands:
            break
        island_mask = labeled == islands[0]
        pixel       = find_bridge_pixel(work, island_mask, rows, cols)
        if pixel is None:
            raise RuntimeError("No bridge pixel found.")
        r, c             = pixel
        work[r, c]       = False
        bridge_mask[r,c] = True

    return bridge_mask


# --------------------------------------------------------------------------- #
# Layer partitioning                                                           #
# --------------------------------------------------------------------------- #

@dataclass
class PartitionResult:
    layer1:   NDArray[np.bool_]
    layer2:   NDArray[np.bool_]
    strategy: str
    score:    int
    bridge1:  NDArray[np.bool_]
    bridge2:  NDArray[np.bool_]


def score_partition(
    layer1: NDArray[np.bool_],
    layer2: NDArray[np.bool_],
) -> tuple[int, NDArray[np.bool_], NDArray[np.bool_]]:
    b1    = compute_bridge_mask(layer1)
    b2    = compute_bridge_mask(layer2)
    l1    = merge_rects_horizontal(layer1 & ~b1)
    l2    = merge_rects_vertical(layer2   & ~b2)
    l3    = merge_rects_horizontal(b1 | b2)
    score = count_cuts(l1) + count_cuts(l2) + count_cuts(l3)
    return score, b1, b2


def _assert_valid_partition(
    layer1:   NDArray[np.bool_],
    layer2:   NDArray[np.bool_],
    matrix:   NDArray[np.bool_],
    strategy: str,
) -> None:
    assert not np.any(layer1 & layer2), \
        f"Strategy '{strategy}': layers are not disjoint"
    assert np.array_equal(layer1 | layer2, matrix), \
        f"Strategy '{strategy}': layers do not cover the full matrix"


def partition_by_run_length(
    matrix: NDArray[np.bool_],
) -> tuple[NDArray[np.bool_], NDArray[np.bool_]]:
    rows, cols = matrix.shape

    horiz_run = np.zeros_like(matrix, dtype=int)
    for r in range(rows):
        c = 0
        while c < cols:
            if matrix[r, c]:
                start = c
                while c < cols and matrix[r, c]:
                    c += 1
                horiz_run[r, start:c] = c - start
            else:
                c += 1

    vert_run = np.zeros_like(matrix, dtype=int)
    for c in range(cols):
        r = 0
        while r < rows:
            if matrix[r, c]:
                start = r
                while r < rows and matrix[r, c]:
                    r += 1
                vert_run[start:r, c] = r - start
            else:
                r += 1

    layer1 = matrix & (horiz_run >= vert_run)
    layer2 = matrix & ~layer1
    return layer1, layer2


def partition_by_rectangle_greed(
    matrix: NDArray[np.bool_],
) -> tuple[NDArray[np.bool_], NDArray[np.bool_]]:
    rows, cols = matrix.shape

    horiz_score = np.zeros((rows, cols), dtype=int)
    vert_score  = np.zeros((rows, cols), dtype=int)

    for r, c, h, w in merge_rects_horizontal(matrix):
        area = h * w
        horiz_score[r:r+h, c:c+w] = np.maximum(horiz_score[r:r+h, c:c+w], area)

    for r, c, h, w in merge_rects_vertical(matrix):
        area = h * w
        vert_score[r:r+h, c:c+w] = np.maximum(vert_score[r:r+h, c:c+w], area)

    layer1 = matrix & (horiz_score >= vert_score)
    layer2 = matrix & ~layer1
    return layer1, layer2


def partition_optimised(
    matrix:  NDArray[np.bool_],
    verbose: bool = False,
) -> PartitionResult:
    strategies = {
        "run_length":      partition_by_run_length,
        "rectangle_greed": partition_by_rectangle_greed,
    }

    best: PartitionResult | None = None

    for name, fn in strategies.items():
        l1, l2        = fn(matrix)
        _assert_valid_partition(l1, l2, matrix, name)
        score, b1, b2 = score_partition(l1, l2)
        if verbose:
            print(f"  strategy '{name}': {score} cut strokes")
        if best is None or score < best.score:
            best = PartitionResult(
                layer1=l1, layer2=l2,
                strategy=name, score=score,
                bridge1=b1, bridge2=b2,
            )

    assert best is not None
    return best


# --------------------------------------------------------------------------- #
# Physical dimensions                                                          #
# --------------------------------------------------------------------------- #

ModuleShape = Literal["square", "circle"]


@dataclass(frozen=True)
class PhysicalLayout:
    module_shape: ModuleShape
    module_mm:    float
    qr_modules:   int
    margin_mm:    float
    px_per_mm:    float = 10.0

    @property
    def module_px(self) -> float:
        return self.module_mm * self.px_per_mm

    @property
    def margin_px(self) -> float:
        return self.margin_mm * self.px_per_mm

    @property
    def size_mm(self) -> float:
        return self.module_mm * self.qr_modules + 2 * self.margin_mm

    @property
    def svg_w(self) -> int:
        return round(self.size_mm * self.px_per_mm)

    @property
    def svg_h(self) -> int:
        return round(self.size_mm * self.px_per_mm)

    @property
    def crosshair_arm_px(self) -> int:
        return max(4, round(self.margin_px * 0.4))

    def describe(self) -> str:
        return (
            f"module: {self.module_shape}  "
            f"{self.module_mm:.3f} mm = {self.module_px:.2f} px  |  "
            f"stencil: {self.size_mm:.1f}×{self.size_mm:.1f} mm  |  "
            f"margin: {self.margin_mm:.2f} mm"
        )


def make_physical_layout(
    module_shape: ModuleShape,
    module_mm:    float,
    qr_modules:   int,
    px_per_mm:    float = 10.0,
) -> PhysicalLayout:
    if module_mm <= 0:
        raise ValueError(f"module_mm must be positive, got {module_mm}")
    if qr_modules < 1:
        raise ValueError(f"qr_modules must be ≥ 1, got {qr_modules}")

    margin_mm = max(3.0, module_mm)

    return PhysicalLayout(
        module_shape=module_shape,
        module_mm=module_mm,
        qr_modules=qr_modules,
        margin_mm=margin_mm,
        px_per_mm=px_per_mm,
    )


# --------------------------------------------------------------------------- #
# SVG building                                                                 #
# --------------------------------------------------------------------------- #

def build_svg(
    rects:   list[tuple[int,int,int,int]],
    matrix:  NDArray[np.bool_],
    rows:    int,
    cols:    int,
    label:   str,
    layout:  PhysicalLayout,
) -> str:
    svg_w  = layout.svg_w
    svg_h  = layout.svg_h
    mod    = layout.module_px
    margin = layout.margin_px
    mark   = layout.crosshair_arm_px
    ox     = (svg_w - cols * mod) / 2
    oy     = (svg_h - rows * mod) / 2
    radius = mod / 2

    mark_centers = [
        (margin / 2,           margin / 2),
        (svg_w - margin / 2,   margin / 2),
        (margin / 2,           svg_h - margin / 2),
        (svg_w - margin / 2,   svg_h - margin / 2),
    ]

    def reg_mark(mx: float, my: float) -> str:
        return (
            f'  <circle cx="{mx:.1f}" cy="{my:.1f}" r="4" fill="none" '
            f'stroke="red" stroke-width="0.75"/>\n'
            f'  <line x1="{mx-mark:.1f}" y1="{my:.1f}" '
            f'x2="{mx+mark:.1f}" y2="{my:.1f}" '
            f'stroke="red" stroke-width="0.75"/>\n'
            f'  <line x1="{mx:.1f}" y1="{my-mark:.1f}" '
            f'x2="{mx:.1f}" y2="{my+mark:.1f}" '
            f'stroke="red" stroke-width="0.75"/>\n'
        )

    lines: list[str] = []

    lines.append(
        f'<svg xmlns="http://www.w3.org/2000/svg" '
        f'viewBox="0 0 {svg_w} {svg_h}" '
        f'width="{svg_w}" height="{svg_h}">'
    )
    lines.append(
        f'  <rect width="{svg_w}" height="{svg_h}" fill="#CCCCCC"/>'
    )

    if layout.module_shape == "circle":
        for r, c in zip(*np.where(matrix)):
            cx = ox + c * mod + radius
            cy = oy + r * mod + radius
            lines.append(
                f'  <circle cx="{cx:.2f}" cy="{cy:.2f}" r="{radius:.2f}" '
                f'fill="white" stroke="none"/>'
            )
        info = f'dots: {int(matrix.sum())}'
    else:
        for r, c, h, w in rects:
            x = ox + c * mod
            y = oy + r * mod
            lines.append(
                f'  <rect x="{x:.2f}" y="{y:.2f}" '
                f'width="{w * mod:.2f}" height="{h * mod:.2f}" '
                f'fill="white" stroke="none"/>'
            )
        info = f'rects: {len(rects)}  cuts: {count_cuts(rects)}'

    for mx, my in mark_centers:
        lines.append(reg_mark(mx, my).rstrip())

    lines.append(
        f'  <text x="{margin:.1f}" y="{svg_h - 6}" '
        f'font-family="monospace" font-size="8" fill="#888888">'
        f'{info}</text>'
    )
    lines.append('</svg>')
    return "\n".join(lines) + "\n"


def save_svg(filename: str, svg_content: str) -> None:
    with open(filename, "w", encoding="utf-8") as f:
        f.write(svg_content)
    print(f"  written: {filename}")


def save_pdf(filename: str, svg_contents: list[tuple[str, str]]) -> None:
    if not HAS_PDF:
        raise RuntimeError(
            "PDF output requires reportlab and svglib.\n"
            "Install with: pip install reportlab svglib"
        )

    A4_W = 210 * mm
    A4_H = 297 * mm
    c    = canvas.Canvas(filename, pagesize=(A4_W, A4_H))

    for svg_string, page_label in svg_contents:
        buf = io.BytesIO(svg_string.encode("utf-8"))
        try:
            drawing = svg2rlg(buf)
        except Exception as exc:
            raise RuntimeError(
                f"svglib failed to parse SVG for page '{page_label}': {exc}"
            ) from exc
        if drawing is None:
            raise RuntimeError(
                f"svglib returned None for page '{page_label}'. "
                "The SVG may be malformed."
            )

        usable_w = A4_W - 20 * mm
        usable_h = A4_H - 20 * mm
        scale    = min(usable_w / drawing.width, usable_h / drawing.height)

        drawing.width     *= scale
        drawing.height    *= scale
        drawing.transform  = (scale, 0, 0, scale, 0, 0)

        x = (A4_W - drawing.width)  / 2
        y = (A4_H - drawing.height) / 2

        c.setFont("Helvetica", 9)
        c.setFillColorRGB(0.5, 0.5, 0.5)
        c.drawCentredString(A4_W / 2, A4_H - 8 * mm, page_label)

        renderPDF.draw(drawing, c, x, y)
        c.showPage()

    c.save()
    print(f"  written: {filename}  ({len(svg_contents)} pages)")


# --------------------------------------------------------------------------- #
# Error-correction level                                                       #
# --------------------------------------------------------------------------- #

# Mapping from the user-facing letter to the qrcode constant.
# L =  7 % data recovery
# M = 15 %
# Q = 25 %
# H = 30 %
_EC_LEVELS: dict[str, int] = {
    "L": qrcode.constants.ERROR_CORRECT_L,
    "M": qrcode.constants.ERROR_CORRECT_M,
    "Q": qrcode.constants.ERROR_CORRECT_Q,
    "H": qrcode.constants.ERROR_CORRECT_H,
}

EcLevel = Literal["L", "M", "Q", "H"]


# --------------------------------------------------------------------------- #
# Main                                                                         #
# --------------------------------------------------------------------------- #

def _generate_circle_stencil(
    matrix:          NDArray[np.bool_],
    rows:            int,
    cols:            int,
    layout:          PhysicalLayout,
    filename_prefix: str,
    pdf_output:      str | None,
) -> None:
    """
    Circle mode: every dark module becomes an independent circle.
    Independent circles cannot create islands or require bridges, so a
    single stencil layer is always sufficient.
    """
    print("\nCircle mode: independent dots — single stencil layer sufficient.")
    print(f"  Dots to cut: {int(matrix.sum())}")

    svg  = build_svg([], matrix, rows, cols, "circles", layout)
    name = f"{filename_prefix}_circles.svg"
    print()
    save_svg(name, svg)

    if pdf_output:
        save_pdf(pdf_output, [(svg, "Circle stencil")])


def _generate_square_stencils(
    matrix:          NDArray[np.bool_],
    rows:            int,
    cols:            int,
    layout:          PhysicalLayout,
    filename_prefix: str,
    pdf_output:      str | None,
) -> None:
    """
    Square mode: modules are merged into rectangles; bridges keep each
    layer's white area connected, requiring two or three layers.
    """
    print("\nEvaluating partition strategies:")
    result = partition_optimised(matrix, verbose=True)
    print(f"  => using '{result.strategy}'  (score: {result.score})")

    bridge1    = result.bridge1
    bridge2    = result.bridge2
    layer1_mat = result.layer1
    layer2_mat = result.layer2

    layer1_cut = layer1_mat & ~bridge1
    layer2_cut = layer2_mat & ~bridge2
    layer3_cut = bridge1    | bridge2

    layer1_rects = merge_rects_horizontal(layer1_cut)
    layer2_rects = merge_rects_vertical(layer2_cut)
    layer3_rects = merge_rects_horizontal(layer3_cut)

    def rects_to_matrix(rects: list[tuple[int,int,int,int]]) -> NDArray[np.bool_]:
        mat = np.zeros((rows, cols), dtype=bool)
        for r, c, h, w in rects:
            mat[r:r+h, c:c+w] = True
        return mat

    union = (
        rects_to_matrix(layer1_rects) |
        rects_to_matrix(layer2_rects) |
        rects_to_matrix(layer3_rects)
    )

    def check(mat: NDArray[np.bool_], label: str) -> None:
        _, n = white_components(mat)
        print(f"  {label}: {n} white component(s)  "
              f"{'OK' if n == 1 else 'FAIL ISLANDS'}")

    print(f"\n  Layer 1 modules : {int(layer1_mat.sum())}")
    print(f"  Layer 2 modules : {int(layer2_mat.sum())}")
    print(f"  Bridge pixels   : {int(layer3_cut.sum())}")

    print("\nConnectivity:")
    check(layer1_cut, "Layer 1")
    check(layer2_cut, "Layer 2")
    check(layer3_cut, "Layer 3")

    print(f"\nUnion == original QR: "
          f"{'PASS' if np.array_equal(union, matrix) else 'FAIL'}")

    total = (count_cuts(layer1_rects)
           + count_cuts(layer2_rects)
           + count_cuts(layer3_rects))

    print(f"\nCut strokes:")
    print(f"  Layer 1 : {count_cuts(layer1_rects)}")
    print(f"  Layer 2 : {count_cuts(layer2_rects)}")
    print(f"  Layer 3 : {count_cuts(layer3_rects)}")
    print(f"  Total   : {total}")

    layers: list[tuple[str, str, list, NDArray[np.bool_]]] = [
        ("layer1_horizontal", "Layer 1 - horizontal", layer1_rects, layer1_cut),
        ("layer2_vertical",   "Layer 2 - vertical",   layer2_rects, layer2_cut),
    ]
    if layer3_cut.any():
        layers.append(
            ("layer3_bridges", "Layer 3 - bridges", layer3_rects, layer3_cut)
        )
    else:
        print("\nNo bridge pixels needed — layer 3 omitted.")

    svgs = [
        (build_svg(rects, mat, rows, cols, label, layout), label)
        for _, label, rects, mat in layers
    ]

    print()
    for (suffix, _, _, _), (svg, _) in zip(layers, svgs):
        save_svg(f"{filename_prefix}_{suffix}.svg", svg)

    if pdf_output:
        save_pdf(pdf_output, svgs)


def generate_stencil_svgs(
    data:            str,
    filename_prefix: str         = "qr_stencil",
    pdf_output:      str | None  = None,
    module_shape:    ModuleShape = "square",
    module_mm:       float       = 6.0,
    ec_level:        EcLevel     = "L",
) -> None:

    qr = qrcode.QRCode(
        version=None,
        error_correction=_EC_LEVELS[ec_level],
        box_size=1,
        border=4,
    )
    qr.add_data(data)
    qr.make(fit=True)

    matrix     = np.array(qr.get_matrix(), dtype=bool)
    rows, cols = matrix.shape

    layout = make_physical_layout(module_shape, module_mm, qr_modules=cols)

    print(f"QR matrix : {rows}×{cols}  |  dark modules: {int(matrix.sum())}")
    print(f"EC level  : {ec_level}")
    print(f"Stencil   : {layout.describe()}")

    if module_shape == "circle":
        _generate_circle_stencil(
            matrix, rows, cols, layout, filename_prefix, pdf_output
        )
    else:
        _generate_square_stencils(
            matrix, rows, cols, layout, filename_prefix, pdf_output
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate multi-layer stencil SVGs (and optionally a PDF) "
                    "from a QR code.",
    )
    parser.add_argument(
        "content",
        nargs="?",
        default="https://projektemacher.org/",
        help="Text or URL to encode in the QR code "
             "(default: https://projektemacher.org/).",
    )
    parser.add_argument(
        "--prefix",
        default="qr_stencil",
        metavar="PREFIX",
        help="Filename prefix for output SVG files (default: qr_stencil).",
    )
    parser.add_argument(
        "-o",
        metavar="FILE",
        dest="pdf_output",
        default=None,
        help="Write all three stencil layers as pages into a single PDF file. "
             "Requires reportlab and svglib.",
    )
    parser.add_argument(
        "--shape",
        choices=["square", "circle"],
        default="square",
        dest="module_shape",
        help="Cut shape of each individual QR module: "
             "'square' (default) → merged rectangular cuts, up to 3 layers; "
             "'circle' → one individual circle per module, always 1 layer.",
    )
    parser.add_argument(
        "--module-size",
        type=float,
        default=6.0,
        metavar="MM",
        dest="module_mm",
        help="Physical size of one QR module in millimetres: "
             "side length for 'square', diameter for 'circle' (default: 6).",
    )
    parser.add_argument(
        "--ec",
        choices=["L", "M", "Q", "H"],
        default="L",
        dest="ec_level",
        metavar="LEVEL",
        help=(
            "QR error-correction level (default: L):\n"
            "  L =  ~7%% data recovery capacity\n"
            "  M = ~15%%\n"
            "  Q = ~25%%\n"
            "  H = ~30%%"
        ),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    generate_stencil_svgs(
        args.content,
        filename_prefix=args.prefix,
        pdf_output=args.pdf_output,
        module_shape=args.module_shape,
        module_mm=args.module_mm,
        ec_level=args.ec_level,
    )


if __name__ == "__main__":
    main()
