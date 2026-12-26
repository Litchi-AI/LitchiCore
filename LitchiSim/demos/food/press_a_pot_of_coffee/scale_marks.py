"""Etched volume graduations on the outside of the glass carafe."""

import numpy as np
from PIL import Image, ImageDraw, ImageFont


def register(frontend):
    size = (240, 832)
    w, h = size
    img = Image.new("RGBA", size, (232, 222, 195, 0))
    pen = ImageDraw.Draw(img)
    ink = (234, 227, 210, 201)
    font = ImageFont.truetype("DejaVuSans.ttf", 40)
    lo, hi = 0.023, 0.113
    for ml in range(50, 401, 50):
        z = 0.015 + ml * 1.0e-6 / (np.pi * 0.0381**2)
        row = round((1 - (z - lo) / (hi - lo)) * (h - 1))
        major = ml % 100 == 0
        pen.line((157 if major else 185, row, 229, row), fill=ink, width=6 if major else 4)
        if major:
            pen.text((140, row), str(ml), font=font, fill=ink, anchor="rm")
    pen.text((190, 17), "mL", font=font, fill=ink, anchor="mt")
    u = np.linspace(0, 1, 27)
    a = np.deg2rad(-137 + 36 * u)
    verts = np.concatenate(
        [np.c_[0.04121 * np.cos(a), 0.04121 * np.sin(a), np.full_like(a, z)] for z in (lo, hi)]
    )
    n = len(u)
    i = np.arange(n - 1)
    faces = np.vstack((np.c_[i, i + 1, i + n + 1], np.c_[i, i + n + 1, i + n]))
    uv = np.concatenate([np.c_[u, np.full_like(u, v)] for v in (0.0, 1.0)])
    frontend.add_mesh(
        "graduations",
        verts,
        faces,
        texcoords=uv,
        albedo_texture=np.asarray(img),
        color=(1.0, 1.0, 1.0),
        solid=False,
    )
