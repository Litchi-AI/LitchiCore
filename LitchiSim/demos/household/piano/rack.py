"""Casement and two facing pages on the console's folding music rest."""

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .motion import melody


def _font(name, size):
    try:
        return ImageFont.truetype(name, size)
    except OSError:
        style = {"timesbd.ttf": "-Bold", "timesi.ttf": "-Italic"}.get(name, "")
        return ImageFont.truetype(f"DejaVuSerif{style}.ttf", size)


def paper():
    im = Image.new("RGB", (2376, 1536), "#fff9e8")
    d = ImageDraw.Draw(im)
    ink = "#2e2922"

    def text(x, y, s, f="times.ttf", pt=39):
        d.text((x, y), s, font=_font(f, pt), fill=ink, anchor="mm")

    for page in range(2):
        x0 = 1188 * page
        if page == 0:
            text(x0 + 594, 134, "Ode to Joy", "timesbd.ttf", 78)
            text(x0 + 590, 210, "Symphony No. 9   ·   IV", "timesi.ttf", 37)
        else:
            text(x0 + 609, 138, "O D E   T O   J O Y", "times.ttf", 31)
        text(x0 + 900, 277, "L. van Beethoven", "timesi.ttf", 34)
        text(x0 + 185, 277, "Allegro", "timesi.ttf", 36)
        for row in range(2):
            start = page * 16 + row * 8
            y0 = 399 + row * 535
            for y in [y0, y0 + 190]:
                for j in range(5):
                    d.line((x0 + 97, y + j * 20, x0 + 1090, y + j * 20), ink, 3)
            for x in [x0 + 97, x0 + 643, x0 + 1090]:
                d.line((x, y0, x, y0 + 270), ink, 3)
            # Engraved treble and bass signs.
            v = np.linspace(-0.5, 10.1, 160)
            rr = 4 + 3.6 * v
            spiral = list(zip(x0 + 150 + rr * np.cos(v), y0 + 54 + rr * np.sin(v)))
            d.line(spiral, ink, 7)
            d.line(
                [
                    (x0 + 121, y0 + 40),
                    (x0 + 166, y0 - 21),
                    (x0 + 161, y0 - 45),
                    (x0 + 146, y0 - 30),
                    (x0 + 169, y0 + 111),
                    (x0 + 157, y0 + 120),
                    (x0 + 142, y0 + 118),
                ],
                ink,
                6,
            )
            d.arc((x0 + 116, y0 + 188, x0 + 168, y0 + 255), 195, 454, ink, 8)
            for off in [201, 225]:
                d.ellipse((x0 + 178, y0 + off - 5, x0 + 188, y0 + off + 5), ink)
            if not start:
                for z in [20, 60, 210, 250]:
                    text(x0 + 213, y0 + z, "4", "timesbd.ttf", 39)

            def note(x, y, hollow=False):
                d.ellipse((x - 14, y - 9, x + 14, y + 9), ink)
                if hollow:
                    d.ellipse((x - 9, y - 5, x + 9, y + 5), "#fff9e8")
                d.line((x + 13, y, x + 13, y - 67), ink, 3)

            for beat, k, t in melody():
                if start <= beat < start + 8:
                    x = x0 + 264 + (beat - start) * 103
                    y = y0 + 110 - 10 * k
                    note(x, y, t >= 1.5)
                    if k == 1:
                        d.line((x - 19, y, x + 19, y), ink, 2)
                    if 1.1 < t < 1.5:
                        d.ellipse((x + 21, y - 5, x + 27, y + 1), ink)
                    if t < 0.5:
                        d.arc((x - 17, y - 67, x + 32, y + 3), 270, 345, ink, 5)
            for beat in range(start, start + 8):
                bar = beat // 4
                if bar == 7 and beat % 2:
                    continue
                x = x0 + 264 + (beat - start) * 103
                ch = "135" if bar % 2 == 0 else "245"
                notes = ch[1:] if beat % 2 else ch[0]
                if bar == 3:
                    notes = "2532"[beat % 4]
                if bar == 7:
                    notes = "25" if beat % 4 == 0 else "135"
                for k in notes:
                    note(x, y0 + 250 - 10 * int(k), bar == 7)
        text(x0 + 594, 1445, str(page + 1))
    a = np.array(im, dtype=float)
    x = np.abs(np.arange(2376) - 1188)
    a *= (1 - 0.23 * np.exp(-x / 42))[None, :, None]
    return Image.fromarray(a.astype("uint8"))
