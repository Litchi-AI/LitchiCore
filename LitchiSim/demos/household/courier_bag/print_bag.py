"""The courier bag's print, drawn in film millimetres: its front, the film's wear and the waybill. All names are made up."""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

PX = 8                          # px per mm
WEAR_PX = PX // 4               # the same for the wear map
INK = (34, 35, 38, 235)
PAPER, THERMAL = (238, 238, 232, 255), (22, 22, 24, 255)
WAYBILL_MM = (76.0, 130.0)


class Canvas:
    """A transparent sheet with its origin at the bottom left, in mm."""

    def __init__(self, width, height, font):
        self.height, self.font = height, font
        self.image = Image.new("RGBA", (int(width * PX), int(height * PX)), (0, 0, 0, 0))
        self.pen = ImageDraw.Draw(self.image)

    def at(self, x, y):
        return x * PX, (self.height - y) * PX

    def text(self, x, y, words, size, fill=INK, anchor="ls"):
        font = ImageFont.truetype(str(self.font), max(6, int(size * PX)))
        self.pen.text(self.at(x, y), words, font=font, fill=fill, anchor=anchor)

    def line(self, points, fill=INK, width=0.4):
        self.pen.line([self.at(*p) for p in points], fill=fill, width=max(1, int(width * PX)))

    def rect(self, x0, y0, x1, y1, fill=None, outline=None, width=0.4):
        self.pen.rectangle([*self.at(x0, y1), *self.at(x1, y0)], fill=fill, outline=outline, width=max(1, int(width * PX)))


def recycle_mark(c, x, y, size):
    """Three chasing arrows round a triangle, 4 and PE-LD with them."""
    corners = np.array([(x, y + size * 0.95), (x - size * 0.55, y), (x + size * 0.55, y)])
    for a, b in zip(corners, np.roll(corners, -1, axis=0)):
        start, end = a + 0.15 * (b - a), a + 0.78 * (b - a)
        c.line([start, end], width=0.45)
        along = (b - a) / np.linalg.norm(b - a)
        across = np.array([-along[1], along[0]])
        c.pen.polygon([c.at(*(end + along * 1.2)), c.at(*(end + across * 0.8)), c.at(*(end - across * 0.8))], fill=INK)
    c.text(x, y + size * 0.3, "4", size * 0.45, anchor="mm")
    c.text(x, y - 2.2, "PE-LD", size * 0.32, anchor="mm")


def barcode(c, x, y, width, height, rng):
    end = x + width
    while x < end:
        bar = rng.choice([0.25, 0.25, 0.5, 0.75])
        if rng.random() < 0.55:
            c.rect(x, y, x + bar, y + height, fill=(18, 18, 18, 255))
        x += bar


def waybill(font, rng) -> Image.Image:
    """A thermal label, upright. Names and phone numbers are left out, as on a privacy waybill."""
    w, h = WAYBILL_MM
    c = Canvas(w, h, font)
    c.rect(0, 0, w, h, fill=PAPER)
    c.rect(2, 2, w - 2, h - 2, outline=THERMAL, width=0.3)
    for y in (112, 92, 70, 50, 28):
        c.line([(2, y), (w - 2, y)], fill=THERMAL, width=0.3)
    barcode(c, 6, 96, 64, 14, rng)
    c.rect(2, 70, 10, 92, fill=THERMAL)
    c.text(6, 81, "收", 5.5, fill=PAPER, anchor="mm")
    for x, y, words, size, anchor in (
            (4, 119, "标准快递", 7.0, "ls"), (w - 4, 120, "代收 ¥0.00", 3.0, "rs"), (4, 114, "2026-11-14  18:42", 2.4, "ls"),
            (38, 93.2, "0000 1204 0078 06", 3.0, "ms"),
            (13, 84.5, "收件: *** (已加码)", 3.4, "ls"), (13, 79, "云湖市沿江区文园路**号", 3.3, "ls"),
            (13, 74, "**小区 3幢 2单元 1102室", 2.9, "ls"),
            (4, 60, "寄", 5.5, "ls"), (13, 62, "寄件: *** (已加码)", 3.0, "ls"), (13, 57, "林西市开元区准心路**仓", 2.6, "ls"),
            (4, 52.5, "内件：服装  数量：1  重量：0.42kg", 2.6, "ls"),
            (4, 22, "签收：", 3.0, "ls"), (4, 14, "已验视  请当面验货后签收", 2.6, "ls"), (4, 5.5, "B-07 云湖", 6.0, "ls")):
        c.text(x, y, words, size, fill=THERMAL, anchor=anchor)
    barcode(c, 6, 32, 40, 14, rng)
    c.rect(52, 31, 72, 47, outline=THERMAL, width=0.25)
    for _ in range(90):                                          # a small 2D code
        i, j = rng.integers(0, 12, 2)
        if rng.random() < 0.6:
            c.rect(53 + i * 1.5, 32 + j * 1.2, 54.4 + i * 1.5, 33.1 + j * 1.2, fill=THERMAL)
    return c.image


def noise(width, height, cell, rng):
    """Smooth 0..1 noise with features of ``cell`` px."""
    small = (rng.random((max(2, height // cell), max(2, width // cell))) * 255).astype(np.uint8)
    return np.asarray(Image.fromarray(small).resize((width, height), Image.BICUBIC), np.float32) / 255.0


def wear_map(width, height, rng) -> np.ndarray:
    """0..1 wear of handled film: scuffs and dust above 0.5, smudges below."""
    image = Image.new("L", (int(width * WEAR_PX), int(height * WEAR_PX)), 128)
    pen = ImageDraw.Draw(image)
    for _ in range(260):
        x, y = rng.uniform(0, width), rng.uniform(0, height)
        angle, length = rng.uniform(0, np.pi), rng.uniform(2, 30)
        end = (x + length * np.cos(angle)) * WEAR_PX, (y + length * np.sin(angle)) * WEAR_PX
        pen.line([(x * WEAR_PX, y * WEAR_PX), end], fill=int(rng.uniform(140, 180)), width=1)
    for _ in range(16):
        x, y, r = rng.uniform(0, width), rng.uniform(0, height), rng.uniform(5, 16)
        pen.ellipse([(x - r) * WEAR_PX, (y - r * 0.7) * WEAR_PX, (x + r) * WEAR_PX, (y + r * 0.7) * WEAR_PX],
                    fill=int(rng.uniform(108, 122)))
    for _ in range(int(width * height / 900)):
        x, y = rng.uniform(0, width), rng.uniform(0, height)
        pen.point((x * WEAR_PX, y * WEAR_PX), fill=int(rng.uniform(185, 230)))
    wear = np.asarray(image.filter(ImageFilter.GaussianBlur(1.0)), np.float32)
    wear = wear + 18 * (noise(wear.shape[1], wear.shape[0], 24, rng) - 0.5)
    return np.clip(wear, 0, 255) / 255.0


def tear_line(c, width, y, ties):
    """The slits between the ``ties``, a printed dashed guide, scissors and the tear-here mark at the tab's end."""
    for a, b in zip(ties[:-1], ties[1:]):
        c.line([(a + 0.5, y), (b - 0.5, y)], fill=(16, 16, 16, 120), width=0.22)
    for x in np.arange(30.0, width - 4, 5.4):
        dash = y - 1.1 + 0.002 * x
        c.line([(x, dash), (min(x + 3.2, width - 4), dash)], fill=(30, 30, 32, 230), width=0.5)
    for bow in (1.3, -1.3):
        c.pen.ellipse([c.at(4.4, y - 4.5 + bow), c.at(6.6, y - 6.7 + bow)], outline=INK, width=int(0.35 * PX))
        c.line([(6.5, y - 5.6 + bow * 0.4), (12.5, y - 5.6 - bow * 0.55)], width=0.4)
    c.text(14.0, y - 7.4, "易撕口", 3.6)
    c.line([(28.5, y - 5.9), (38, y - 5.9)], width=0.5)
    c.pen.polygon([c.at(40.5, y - 5.9), c.at(37.6, y - 4.5), c.at(37.6, y - 7.3)], fill=INK)
    c.text(width - 12, y - 6.6, "沿虚线撕开", 2.8, fill=(34, 35, 38, 210), anchor="rs")
    c.text(width - 12, y + 3.6, "封口处", 2.4, fill=(34, 35, 38, 170), anchor="rs")


def front(font, width, height, line, ties, rng) -> np.ndarray:
    """The front panel's print as 0..1 RGBA, rubbed thin in places; the perforation lies at ``line``."""
    c = Canvas(width, height, font)
    tear_line(c, width, line, ties)
    middle = width / 2
    c.text(middle, 268, "快递专用袋", 17.0, anchor="ms")
    c.text(middle, 259, "EXPRESS  BAG", 5.0, anchor="ms", fill=(34, 35, 38, 200))
    c.rect(24, 254.5, width - 24, 255.3, fill=(34, 35, 38, 190))
    c.text(middle, 248, "撕开后不可复原  ·  请勿二次使用  ·  如有破损请拒收", 4.2, anchor="ms")
    c.text(middle, 36, "本袋为一次性快递包装  撕开后不可复原  请勿二次使用", 3.6, anchor="ms", fill=(34, 35, 38, 210))
    c.text(middle, 30, "防水  防撕  加厚 9 丝    Co-ex PE  90 µm", 3.0, anchor="ms", fill=(34, 35, 38, 190))
    recycle_mark(c, 32, 18, 8.0)
    c.text(width - 22, 20, "No.4", 5.0, anchor="rs")
    c.text(width - 22, 14, "300×400mm", 3.2, anchor="rs")
    ink = np.asarray(c.image).astype(np.float32)
    ink[..., 3] *= np.clip(0.72 + 0.5 * noise(ink.shape[1], ink.shape[0], 10, rng), 0, 1)
    return np.asarray(Image.fromarray(ink.astype(np.uint8)).filter(ImageFilter.GaussianBlur(0.6)), np.float32) / 255.0
