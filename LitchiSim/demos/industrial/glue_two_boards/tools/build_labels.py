"""Author the pale planed-pine albedo and the generic PVA bottle label in ``data/runtime/glue_two_boards/``.

    python -m demos.industrial.glue_two_boards.tools.build_labels

The albedo is derived from the CC0 coated-pine map; the label lettering uses DejaVu Sans (see SOURCES.md there).
Deterministic.
"""
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFont

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "data/runtime/glue_two_boards"
FONTS = "/usr/share/fonts/truetype/dejavu"


def planed_pine(out: Path = OUT) -> None:
    """Desaturate and lift the coated-pine albedo, keeping its growth-ring and knot contrast."""
    im = Image.open(out / "textures/coated_pine/coated_pine_diff_2k.jpg").convert("RGB")
    a = np.asarray(ImageEnhance.Color(im).enhance(.20), dtype=np.float32)
    a = np.clip(a * .65 + np.array([83, 78, 66], np.float32), 0, 255).astype(np.uint8)
    Image.fromarray(a).save(out / "textures/coated_pine/planed_pine_diff_2k.jpg", quality=95)


def bottle_label(out: Path = OUT) -> None:
    """A wrap-around label with two identical panels and no commercial logo."""
    label = Image.new("RGB", (1024, 512), (229, 220, 195))
    d = ImageDraw.Draw(label)
    for y0, y1 in ((18, 42), (448, 492)):
        d.rectangle((0, y0, 1024, y1), fill=(139, 32, 28))
    for cx in (256, 768):
        d.rounded_rectangle((cx - 191, 72, cx + 191, 404), radius=12, fill=(40, 48, 38))

        def text(y, s, size, color, bold=True):
            font = ImageFont.truetype(f"{FONTS}/DejaVuSans-Bold.ttf" if bold else f"{FONTS}/DejaVuSans.ttf", size)
            d.text((cx, y), s, font=font, fill=color, anchor="mt")

        text(99, "WOOD", 57, (241, 234, 210))
        text(164, "GLUE", 72, (241, 234, 210))
        text(258, "PVA  |  INTERIOR", 22, (228, 219, 189))
        d.line((cx - 145, 306, cx + 145, 306), fill=(194, 172, 124), width=2)
        text(324, "ALIPHATIC RESIN", 19, (228, 219, 189))
        text(361, "237 mL", 23, (228, 219, 189), False)
    a = np.asarray(label, dtype=np.float32)
    a += np.random.default_rng(6).normal(0, .8, a.shape[:2])[..., None]
    Image.fromarray(np.uint8(np.clip(a, 0, 255))).save(out / "bottle_label.png")


if __name__ == "__main__":
    planed_pine()
    bottle_label()
    print(f"authored the planed pine albedo and the bottle label in {OUT}", flush=True)
