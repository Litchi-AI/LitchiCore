"""The look's albedo maps: static images of the board around the field window, the wall, the cork board and the
eraser (numpy, scipy, Pillow; linear albedo returned as sRGB8), and the live ones recomputed every recorded
frame from the field on the GPU: the field window's albedo and the felt's working face.

Chalk: alpha = 1 - exp(-kappa (C + E)) under the scratches, a pixel's partial coverage on the tooth's peaks,
albedo = slate + (chalk - slate) alpha. Marker: A = F (1 + 0.15 S) + H + G (+ the face's static OD), albedo =
paint x exp(-A) per channel. Roughness and normal maps of the source look are not carried by the OVRTX bundle.
"""

import functools

import numpy as np
import warp as wp
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage

from .field import smoothstep as smooth  # Warp's, for the kernels (smoothstep below is numpy's)

_LIN = np.linspace(0, 1, 4096)
_LUT = (np.where(_LIN <= 0.0031308, 12.92 * _LIN, 1.055 * _LIN ** (1 / 2.4) - 0.055) * 255 + 0.5).astype(np.uint8)


def srgb8(x):
    """Linear [0, 1] to sRGB uint8."""
    return _LUT[np.clip((np.asarray(x) * 4095).astype(np.int32), 0, 4095)]


def linear(srgb):
    """sRGB [0, 1] to linear."""
    s = np.asarray(srgb, np.float32)
    return np.where(s <= 0.04045, s / 12.92, ((s + 0.055) / 1.055) ** 2.4)


def blur(a, sigma_y, sigma_x=None):
    return ndimage.gaussian_filter(a, (sigma_y, sigma_y if sigma_x is None else sigma_x), mode="mirror")


def noise(shape, scale_px, rng, octaves=3):
    """Smooth value noise in about [-1, 1]: blurred white noise summed over octaves."""
    out = np.zeros(shape, np.float32)
    amp, total = 1.0, 0.0
    for o in range(octaves):
        n = blur(rng.standard_normal(shape).astype(np.float32), max(scale_px / 2 ** o, 0.6))
        out += amp * n / (n.std() + 1e-9)
        total += amp
        amp *= 0.5
    return out / total


def smoothstep(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0, 1)
    return t * t * (3 - 2 * t)


def resize(a, shape, method=Image.BILINEAR):
    """A float image (H, W[, C]) resized to ``shape`` (rows, cols)."""
    a = np.asarray(a, np.float32)
    if a.ndim == 3:
        return np.stack([resize(a[..., k], shape, method) for k in range(a.shape[2])], -1)
    return np.asarray(Image.fromarray(a, "F").resize((shape[1], shape[0]), method), np.float32)


def lines(shape, polylines, values, width=1):
    """A float coverage image of polylines [(n, 2) pixel x, y] drawn with ``values``."""
    img = Image.new("F", (shape[1], shape[0]), 0.0)
    draw = ImageDraw.Draw(img)
    for pts, value in zip(polylines, values, strict=True):
        draw.line([tuple(map(float, p)) for p in pts], fill=float(value), width=width)
    return np.asarray(img, np.float32)


# ============================================================================= chalk
CHALK = np.array([0.82, 0.82, 0.79])  # deposited chalk
SLATE = np.array([0.028, 0.095, 0.070])  # the board's paint
FELT = np.array([0.025, 0.025, 0.028])
FELT_DUST = np.array([0.75, 0.74, 0.70])
TRAY_OLD, TRAY_NEW = np.array([0.50, 0.48, 0.43], np.float32), np.array([0.84, 0.84, 0.81], np.float32)
OUTER_RES = 0.002  # m per pixel of the face's map around the field window


class ChalkTextures:
    """The chalkboard's static albedo maps, each a function of the seed (render frame: x, z as the world's)."""

    def __init__(self, L, seed=0):
        self.L, self.seed = L, seed

    def rng(self, k):
        return np.random.default_rng(self.seed * 1000 + k)

    @functools.cached_property
    def board_tone(self):
        """The paint's low-frequency mottling over the whole face (+-5% at 0.4 m, +-3% at 0.1 m)."""
        res = OUTER_RES
        (x0, x1), (z0, z1) = self.L.BOARD["x"], self.L.BOARD["z"]
        shape = (round((z1 - z0) / res), round((x1 - x0) / res))
        rng = self.rng(10)
        return 1 + 0.05 * noise(shape, 0.4 / res, rng, octaves=1) + 0.03 * noise(shape, 0.1 / res, rng, octaves=1)

    def board_outer(self, field, res=OUTER_RES):
        """The whole writing face matched to the field's initial board: the old layer outside has the field's
        median C and E, and within 10 cm of the window it continues the window's local average."""
        from .chalk import KAPPA

        L, field_c, field_e = self.L, field.C.numpy(), field.E.numpy()
        (x0, x1), (z0, z1) = L.BOARD["x"], L.BOARD["z"]
        w, h = round((x1 - x0) / res), round((z1 - z0) / res)
        rng = self.rng(1)
        X, Z = np.meshgrid(x0 + (np.arange(w) + 0.5) * res, z1 - (np.arange(h) + 0.5) * res)
        field_alpha = 1 - np.exp(-KAPPA * (field_c + field_e))
        med_e, med_c = float(np.median(field_e)) * KAPPA, float(np.median(field_c)) * KAPPA
        band = smoothstep(1.25, 1.45, Z) * (1 - smoothstep(2.10, 2.40, Z))
        e = np.clip(med_e * (0.75 + 0.35 * band) * (1 + 0.25 * noise((h, w), 120, rng)), 0, None)
        # The haze in long horizontal wipe streaks (8 mm x 10-30 cm) over a gentle large-scale variation.
        streak = sum(blur(rng.standard_normal((h, w)).astype(np.float32), sy, sx) for sx, sy in ((50, 4), (150, 8)))
        streak /= streak.std() + 1e-9
        c = np.clip(med_c * (0.7 + 0.4 * band) * (1 + 0.35 * streak + 0.15 * noise((h, w), 120, rng)), 0, None)
        # Ghost writing: random hand-like strokes, lightly pressed into the pores (E).
        polys, values = [], []
        for _ in range(int(w * h * res * res * 25)):
            p = np.array([rng.uniform(0, w), rng.uniform(h * 0.15, h * 0.85)])
            pts = [p.copy()]
            d = rng.uniform(0, 2 * np.pi)
            for _ in range(rng.integers(3, 9)):
                d += rng.normal(0, 0.9)
                p = p + rng.uniform(4, 14) * np.array([np.cos(d), np.sin(d)])
                pts.append(p.copy())
            polys.append(np.round(pts))
            values.append(rng.uniform(0.6, 1.0))
        e += 0.04 * blur(lines((h, w), polys, values, width=2), 0.7)
        # Dust: a 5-10 cm haze above the bottom frame, a few-mm line along every frame edge.
        c += 0.18 * np.exp(-(Z - z0) / 0.05) * (1 + 0.4 * noise((h, w), 30, rng))
        edge = np.minimum.reduce([X - x0, x1 - X, Z - z0, z1 - Z])
        c += 0.35 * np.exp(-edge / 0.0025) * (1 + 0.5 * noise((h, w), 6, rng))
        # Near the field: its local average (edge-padded, blurred), fading out over 10 cm.
        win = L.window_rect()
        fa = resize(field_alpha, (field_alpha.shape[0] // 4, field_alpha.shape[1] // 4), Image.BOX)
        fc = resize(field_c, fa.shape, Image.BOX)
        fx0, fz1 = round((win["x0"] - x0) / res), round((z1 - win["z0"] - win["height"]) / res)
        alpha_tot = 1 - np.exp(-(c + e))
        near_a = np.full((h, w), np.nan, np.float32)
        near_c = near_a.copy()
        near_a[fz1:fz1 + fa.shape[0], fx0:fx0 + fa.shape[1]] = fa[:h - fz1, :w - fx0]
        near_c[fz1:fz1 + fa.shape[0], fx0:fx0 + fa.shape[1]] = fc[:h - fz1, :w - fx0]
        inside = ~np.isnan(near_a)
        dist, (iy, ix) = ndimage.distance_transform_edt(~inside, return_indices=True)
        ext_a = blur(near_a[iy, ix], 0.03 / res)
        ext_c = blur(near_c[iy, ix], 0.03 / res)
        wgt = np.exp(-dist * res / 0.06)
        alpha = alpha_tot * (1 - wgt) + ext_a * wgt
        tone = self.board_tone[..., None]
        return srgb8(SLATE * tone + (CHALK - SLATE * tone) * alpha[..., None])

    def scratches(self, shape):
        """Fine scratches holding chalk (0.1-0.3 mm wide, 2-20 cm, alpha 0.2-0.4) as a coverage over the field
        window (``shape`` rows x cols), laid out over the whole face (the window shows the ones crossing it)."""
        L = self.L
        win = L.window_rect()
        rng = self.rng(3)
        (fx0, fx1), (fz0, fz1) = L.BOARD["x"], L.BOARD["z"]
        h, w = shape
        res = win["width"] / w
        top = win["z0"] + win["height"]
        polys, values = [], []
        for _ in range(int((fx1 - fx0) * (fz1 - fz0) * 14)):
            p = np.array([rng.uniform(fx0, fx1), rng.uniform(fz0, fz1)])
            ang = rng.normal(0.35, 0.5) if rng.uniform() < 0.7 else rng.uniform(0, np.pi)
            q = p + rng.uniform(0.02, 0.2) * np.array([np.cos(ang), np.sin(ang)])
            alpha = float(rng.uniform(0.2, 0.4))
            a = ((p[0] - win["x0"]) / res, (top - p[1]) / res)
            b = ((q[0] - win["x0"]) / res, (top - q[1]) / res)
            if max(a[0], b[0]) < 0 or min(a[0], b[0]) > w or max(a[1], b[1]) < 0 or min(a[1], b[1]) > h:
                continue
            polys.append(np.array([a, b]))
            values.append(alpha)
        return lines(shape, polys, values) * min(1.0, 0.00025 / res)  # 0.25 mm wide lines in res-wide pixels

    def wall(self, size, colour, board, hands, res=0.01, seed=4):
        """Old latex paint (``size``: width, height, bottom z; x from the wall's left end): mottling, grime near
        the floor and at hand height by the board's ends (``hands``), chalk haze around the board (``board``:
        the frame's x and z ranges in wall coordinates)."""
        rng = self.rng(seed)
        w, h = round(size[0] / res), round(size[1] / res)
        X, Z = np.meshgrid((np.arange(w) + 0.5) * res, size[2] + size[1] - (np.arange(h) + 0.5) * res)
        tone = 1 + 0.035 * noise((h, w), 40, rng) + 0.015 * noise((h, w), 4, rng)
        alb = np.asarray(colour) * tone[..., None]
        grime = np.clip(0.5 + 0.5 * noise((h, w), 15, rng), 0, 1) * smoothstep(1.9, 0.9, Z) * smoothstep(0.6, 1.0, Z)
        for x0, x1 in hands:
            band = smoothstep(x0 - 0.2, x0, X) * (1 - smoothstep(x1, x1 + 0.2, X))
            alb *= (1 - 0.32 * (grime * band)[..., None])
        for _ in range(40):
            x0, x1 = hands[rng.integers(len(hands))]
            cx, cz = rng.uniform(x0 - 0.1, x1 + 0.1), rng.uniform(1.0, 1.9)
            m = ((X - cx) / rng.uniform(0.03, 0.07)) ** 2 + ((Z - cz) / rng.uniform(0.04, 0.10)) ** 2 < 1
            alb[m] *= rng.uniform(0.8, 0.92)
        alb *= (1 - 0.10 * grime[..., None])
        (bx0, bx1), (bz0, bz1) = board
        d = np.hypot(np.maximum(np.maximum(bx0 - X, X - bx1), 0), np.maximum(np.maximum(bz0 - Z, Z - bz1), 0))
        haze = 0.10 * np.exp(-d / 0.15) * (1 + 0.5 * noise((h, w), 10, rng)) * (1 + (Z < bz0))
        alb = alb + (CHALK - alb) * np.clip(haze, 0, 0.3)[..., None]
        alb *= 1 - 0.05 * np.clip(noise((h, w), 3, rng), 0, 1)[..., None]  # roller marks, spots
        return srgb8(alb)

    def pine(self, res=0.0004):
        """The eraser's backing, a 160 x 160 mm tile (grain along the long side): dark-stained varnished pine, the
        grain faint, chalk in finger dabs."""
        rng = self.rng(7)
        n = round(0.16 / res)
        rings = blur(noise((n, n), 3, rng, octaves=2), 20, 1)  # grain runs along image y
        ring = 0.5 + 0.5 * np.sin(rings * 9 + np.arange(n)[None, :] * 0.06)
        dabs = np.clip(blur((rng.random((n, n)) < 0.006).astype(np.float32), 9) * 400, 0, 1)
        alb = 0.62 * (np.array([0.30, 0.20, 0.12]) * (0.92 + 0.12 * ring[..., None]))
        alb = alb + (CHALK - alb) * (0.22 * dabs * (0.6 + 0.4 * noise((n, n), 2, rng)) + 0.04)[..., None]
        return srgb8(alb)

    def felt_side(self, height, res=0.0002):
        """Charcoal wool felt seen from the side (v = 0 at the working face, 1 at the backing): a chalk-white rim
        up the bottom with a wandering top, a grey haze above it, mottling and soft clumps of chalk."""
        rng = self.rng(8)
        w, h = round(0.16 / res), round(height / res)
        V = (np.arange(h)[::-1, None] + 0.5) * res
        fib = noise((h, w), 1.2, rng, octaves=2)
        mott = noise((h, w), 10, rng)
        rim = 0.0052 + 0.0010 * noise((1, w), 60, rng, octaves=2) + 0.0003 * noise((1, w), 10, rng)
        band = 1 / (1 + np.exp((V - rim) / 0.0006))
        haze = np.exp(-np.maximum(V - rim, 0) / 0.004)
        clumps = np.clip(blur((rng.random((h, w)) < 0.0012).astype(np.float32), 6) * 450, 0, 1)
        beta = 0.10 + 0.05 * mott + 0.55 * band * (0.9 + 0.2 * mott) + 0.12 * haze + 0.15 * clumps
        beta = np.clip(beta * (0.92 + 0.16 * (fib * 0.5 + 0.5)), 0, 0.82)
        felt = FELT * (1 + 0.3 * fib[..., None])
        return srgb8(felt + (FELT_DUST - felt) * beta[..., None])

    def clock(self, px=400, hm=(3, 40)):
        """A plain wall clock face: white dial, black ticks and numerals, hands at ``hm``; faded, a little grimy."""
        img = Image.new("RGB", (px, px), (30, 30, 32))
        d = ImageDraw.Draw(img)
        c, r = px / 2, px / 2 * 0.9
        d.ellipse([c - r, c - r, c + r, c + r], fill=(238, 236, 228))
        try:
            font = ImageFont.load_default(size=int(px * 0.09))
        except TypeError:  # Pillow < 10.1
            font = ImageFont.load_default()
        for k in range(60):
            a = k * np.pi / 30 - np.pi / 2
            r0 = r * (0.86 if k % 5 == 0 else 0.92)
            d.line([(c + r0 * np.cos(a), c + r0 * np.sin(a)), (c + r * 0.97 * np.cos(a), c + r * 0.97 * np.sin(a))],
                   fill=(20, 20, 20), width=4 if k % 5 == 0 else 1)
            if k % 5 == 0:
                n = str(k // 5 or 12)
                x0, y0, x1, y1 = d.textbbox((0, 0), n, font=font)
                d.text((c + r * 0.72 * np.cos(a) - (x1 - x0) / 2 - x0, c + r * 0.72 * np.sin(a) - (y1 - y0) / 2 - y0), n,
                       font=font, fill=(20, 20, 20))
        for length, width, ang in ((0.5, 8, (hm[0] % 12 + hm[1] / 60) * np.pi / 6), (0.78, 5, hm[1] * np.pi / 30)):
            a = ang - np.pi / 2
            d.line([(c, c), (c + r * length * np.cos(a), c + r * length * np.sin(a))], fill=(15, 15, 15), width=width)
        a = np.asarray(img, np.float32) / 255  # display values
        grime = 1 - 0.06 * np.clip(noise(a.shape[:2], 40, self.rng(286)), 0, 1)[..., None]
        return (np.clip((a * 0.92 + 0.04 * np.array([1.0, 0.95, 0.8])) * grime, 0, 1) * 255 + 0.5).astype(np.uint8)

    def tray_dust(self, x0, nx, ny=65, res=0.001):
        """The dust in the tray under the board window: the old grey dust whitened as at the end of a wipe, mostly
        within 2 cm of the face and under the wiped bands. Rows off the face (row 0 at the face), columns along x
        from ``x0``."""
        rng = self.rng(14)
        y = (np.arange(ny) + 0.5) * res
        x = x0 + (np.arange(nx) + 0.5) * res
        under = smoothstep(-1.55, -1.40, x) * (1 - smoothstep(-0.80, -0.65, x))
        settled = 0.35 * np.exp(-y / 0.008)[:, None] * under[None, :]
        a = 1 - np.exp(-settled * np.clip(1 + 0.6 * noise((ny, nx), 8, rng), 0, None))
        return srgb8(TRAY_OLD + (TRAY_NEW - TRAY_OLD) * a[..., None])


@wp.kernel
def chalk_albedo(C: wp.array2d(dtype=float), E: wp.array2d(dtype=float), scratch: wp.array2d(dtype=float),
                 q: wp.array2d(dtype=float), slate: wp.array2d(dtype=wp.vec3), kappa: float, grain: float, chalk: wp.vec3,
                 lut: wp.array(dtype=wp.uint8), out: wp.array3d(dtype=wp.uint8)):
    """alpha = 1 - exp(-kappa (C + E)) under the scratches; a pixel's partial coverage sits on the tooth's peaks
    (q: the tooth height's quantile, so the mean is kept): chalk grains, the faint old layer stays a haze."""
    r, c = wp.tid()
    s = scratch[r, c]
    a = 1.0 - wp.exp(-kappa * (C[r, c] + E[r, c])) * (1.0 - s)
    peaks = wp.clamp((q[r, c] - (1.0 - a)) / 0.3 + 0.5, 0.0, 1.0)
    a = a + grain * smooth(0.06, 0.2, a) * (peaks - a)
    sl = slate[r, c]
    alb = sl + (chalk - sl) * a
    for k in range(3):
        out[r, c, k] = lut[wp.clamp(int(alb[k] * 4095.0), 0, 4095)]


class ChalkLive:
    """The chalk field window's albedo (RGB8 sRGB), recomputed whole on the GPU from the field (about a
    millisecond); ``grain``: chalk grains on the tooth (more read as coarse salt). And the felt's working face."""

    def __init__(self, L, tex, field, grain=0.35):
        from .chalk import KAPPA

        self.L, self.field, self.device = L, field, field.device
        self.kappa, self.grain = float(KAPPA), float(grain)
        self.rows, self.cols = rows, cols = field.shape
        h = field.h.numpy()
        q = np.empty(h.size, np.float32)
        q[np.argsort(h, axis=None)] = (np.arange(h.size) + 0.5) / h.size
        # The face's tone over the window (board_tone, shared with the outer board), at the field's resolution.
        win, (bx0, bx1), (bz0, bz1) = L.window_rect(), L.BOARD["x"], L.BOARD["z"]
        tone = tex.board_tone
        tres = (bx1 - bx0) / tone.shape[1]
        c0 = int(round((win["x0"] - bx0) / tres))
        r0 = int(round((bz1 - win["z0"] - win["height"]) / tres))
        crop = tone[r0:r0 + max(2, int(round(win["height"] / tres))), c0:c0 + max(2, int(round(win["width"] / tres)))]
        tone = resize(crop, (rows, cols), Image.BICUBIC)
        a2 = lambda x: wp.array(np.ascontiguousarray(x, np.float32), dtype=float, device=self.device)  # noqa: E731
        self.q, self.scratch = a2(q.reshape(h.shape)), a2(tex.scratches((rows, cols)))
        self.slate = wp.array(np.ascontiguousarray(SLATE[None, None, :] * tone[..., None], np.float32), dtype=wp.vec3,
                              device=self.device)
        self.lut = wp.array(_LUT, dtype=wp.uint8, device=self.device)
        self.out = wp.zeros((rows, cols, 3), dtype=wp.uint8, device=self.device)
        self.felt = ChalkFelt(L)

    def board(self):
        f = self.field
        wp.launch(chalk_albedo, dim=(self.rows, self.cols), device=self.device, inputs=[
            f.C, f.E, self.scratch, self.q, self.slate, self.kappa, self.grain, wp.vec3(*map(float, CHALK)), self.lut,
            self.out])
        return self.out.numpy()

    def felt_face(self):
        return self.felt.paint(self.field.load.numpy() + self.field.surf.numpy())


class FeltFace:
    """The felt's working face: 296 x 100 px (0.5 mm) over 148 x 50 mm, s along the long side, image row 0 at the
    felt mesh's +x edge."""

    h, w = 100, 296

    def __init__(self, L):
        self.L = L

    def cells(self, values):
        """Per-cell values (cells[, 3]) as (nx, ny[, 3]) in the image's row order."""
        L = self.L
        values = np.asarray(values, np.float32).reshape(L.FELT["nx"], L.FELT["ny"], *np.shape(values)[1:])
        return values[::-1] if L.SIDE < 0 else values  # an unmirrored render frame: row 0 is the +x cells


class ChalkFelt(FeltFace):
    """Whiter on the strips' crowns and at the edges, fibre speckle."""

    def __init__(self, L, strips=10, seed=0):
        super().__init__(L)
        rng = np.random.default_rng(seed)
        x = (np.arange(self.h)[::-1] + 0.5) / self.h  # image row 0 is the felt's +x edge (st v = 1)
        crown = 0.5 + 0.5 * np.cos(2 * np.pi * (x * strips - 0.5))
        yy = (np.arange(self.w) + 0.5) / self.w
        edge = np.maximum(np.exp(-np.minimum(x, 1 - x)[:, None] * 50 / 2.5), np.exp(-np.minimum(yy, 1 - yy)[None, :] * 148 / 4))
        speck = blur((rng.random((self.h, self.w)) < 0.04).astype(np.float32), 0.6) * 2.5
        self.pattern = (0.85 + 0.3 * crown[:, None]) * (1 + 0.15 * noise((self.h, self.w), 2, rng))
        self.extra = 0.2 * edge + 0.15 * speck

    def paint(self, load):
        """RGB8 of the cells' chalk (nx * ny C mm^2: worked-in load plus loose surface chalk)."""
        from .chalk import FELT_WHITE

        load = self.cells(load)
        img = resize(FELT_WHITE["beta_max"] * (1 - np.exp(-load / FELT_WHITE["l_s"])), (self.h, self.w))
        b = np.clip(img * self.pattern + self.extra * smoothstep(0.0, 0.3, img), 0, 0.8)
        return srgb8(FELT + (FELT_DUST - FELT) * b[..., None])


# ============================================================================= marker
PAINT = np.array([0.80, 0.805, 0.80])  # the lacquered steel's white, neutral a little cool
FACE_RES = 0.001  # m per pixel of the face's static maps (the field is 0.5 mm)
FELT_BLACK = 0.02  # albedo of a full felt: ink darkens black felt only a little


class MarkerTextures:
    """The whiteboard's static albedo maps, each a function of the seed."""

    def __init__(self, L, seed=0):
        self.L, self.seed = L, seed
        self.face = self._face()

    def rng(self, k):
        return np.random.default_rng(self.seed * 1000 + k)

    def _face(self):
        """The writing face at FACE_RES (row 0 at its top): the paint's tone (rgb) and the ink OD the fields do not
        carry (grey dust along the frame, heaviest at the bottom; dry ink specks, more low down; years of uneven
        haze in the writing band; faint rings where magnets sat)."""
        (x0, x1), (z0, z1) = self.L.BOARD["x"], self.L.BOARD["z"]
        res, rng = FACE_RES, self.rng(1)
        h, w = round((z1 - z0) / res), round((x1 - x0) / res)
        X, Z = np.meshgrid(x0 + (np.arange(w) + 0.5) * res, z1 - (np.arange(h) + 0.5) * res)
        corner = np.hypot(np.minimum(X - x0, x1 - X), np.minimum(Z - z0, z1 - Z))
        tone = (1 + 0.012 * noise((h, w), 0.3 / res, rng, 1) + 0.006 * noise((h, w), 0.05 / res, rng, 1))[..., None]
        tone = tone * (1 - np.array([0.0, 0.01, 0.03]) * np.exp(-corner / 0.07)[..., None])  # yellowed corners
        edge = np.minimum.reduce([X - x0, x1 - X, Z - z0, z1 - Z])
        dust = 0.45 * np.exp(-edge / 0.0015) * np.clip(1 + 0.6 * noise((h, w), 4, rng), 0, None) * (1 + 1.2 * (Z - z0 < 0.002))
        od = dust[..., None] * np.array([1.0, 1.03, 1.10])  # warm grey
        band = np.exp(-((Z - 1.4) / 0.4) ** 2) * smoothstep(0.03, 0.06, edge)
        haze = 0.035 * band * np.clip(0.6 + 0.8 * noise((h, w), 0.12 / res, rng, 2), 0, None)
        od = od + haze[..., None] * np.array([1.0, 1.04, 1.12])
        for _ in range(int((x1 - x0) * (z1 - z0) * 8)):  # specks: 0.3-1.5 mm, 40-80 %, low down
            cx, cz = rng.uniform(x0, x1), z0 + (z1 - z0) * rng.uniform(0, 1) ** 2
            r = rng.uniform(0.15, 0.75) * 1e-3
            m = ((X - cx) ** 2 + (Z - cz) ** 2) < (r + res / 2) ** 2
            od[m] += rng.uniform(0.9, 2.2) * min(1.0, np.pi * r * r / res ** 2)
        for cx, cz in ((-0.80, 2.00), (-0.62, 2.045), (-0.30, 2.05), (-0.86, 1.80)):  # magnet rings, 25-35 mm
            d = np.hypot(X - cx, Z - cz)
            od += 0.08 * np.exp(-((d - rng.uniform(0.012, 0.017)) / 0.0012) ** 2)[..., None]
        return dict(tone=tone.astype(np.float32), od=od.astype(np.float32))

    def field_static(self, shape):
        """The face's tone and extra OD over the field window, resized to the field's ``shape`` (rows, cols)."""
        L = self.L
        g = L.grid()
        rows, cols = round(g["rows"] * g["res"] / FACE_RES), round(g["cols"] * g["res"] / FACE_RES)
        r0 = round((L.BOARD["z"][1] - (L.FACE_ORIGIN[2] + L.FIELD["v"][1])) / FACE_RES)
        c0 = round(L.FIELD["u"][0] / FACE_RES)
        up = lambda a: resize(a[r0:r0 + rows, c0:c0 + cols], shape)  # noqa: E731
        return dict(tone=up(self.face["tone"]), od=up(self.face["od"]))

    def board_outer(self, field):
        """The whole face at FACE_RES for the parts outside the field window: the field's haze and ghosts mirrored
        out of the window, so its edges meet them (the written film is not mirrored)."""
        f = self.face
        h, w = f["od"].shape[:2]
        half = lambda a: resize(a, (a.shape[0] // 2, a.shape[1] // 2), Image.BOX)  # noqa: E731
        hg = half(field.H.numpy()) + half(field.G.numpy())
        L = self.L
        r0 = round((L.BOARD["z"][1] - (L.FACE_ORIGIN[2] + L.FIELD["v"][1])) / FACE_RES)
        c0 = round(L.FIELD["u"][0] / FACE_RES)
        hg = np.pad(hg, ((r0, max(h - r0 - hg.shape[0], 0)), (c0, max(w - c0 - hg.shape[1], 0)), (0, 0)),
                    mode="symmetric")[:h, :w]
        return srgb8(PAINT * f["tone"] * np.exp(-(hg + f["od"])))

    def wall(self, size, colour, board, res=0.002, seed=4):
        """The front wall's latex paint (``size``: width, height, its left edge's x): roller texture, grime at hand
        height by the board's ends, a faint ring of ink dust round the frame (``board``: its x and z ranges),
        marker strokes that went past the board's left edge."""
        rng = self.rng(seed)
        w, h = round(size[0] / res), round(size[1] / res)
        X, Z = np.meshgrid(size[2] + (np.arange(w) + 0.5) * res, size[1] - (np.arange(h) + 0.5) * res)
        alb = np.asarray(colour) * (1 + 0.03 * noise((h, w), 0.4 / res, rng, 2) + 0.012 * noise((h, w), 3, rng))[..., None]
        (bx0, bx1), (bz0, bz1) = board
        d = np.hypot(np.maximum(np.maximum(bx0 - X, X - bx1), 0), np.maximum(np.maximum(bz0 - Z, Z - bz1), 0))
        hand = np.exp(-((Z - 1.4) / 0.35) ** 2) * (np.exp(-np.abs(X - bx0) / 0.25) + np.exp(-np.abs(X - bx1) / 0.25))
        grime = 0.07 * hand * np.clip(0.6 + noise((h, w), 0.05 / res, rng), 0, None) + 0.04 * np.exp(-d / 0.04)
        alb = alb * (1 - np.clip(grime, 0, 0.3))[..., None]
        for k in range(4):  # past the left edge: thin, partly wiped
            z, ln = rng.uniform(1.35, 1.95), rng.uniform(0.006, 0.03)
            a = ((bx0 - 0.002 - size[2]) / res, (size[1] - z) / res)
            b = ((bx0 - 0.002 - ln - size[2]) / res, (size[1] - z - rng.uniform(-0.006, 0.006)) / res)
            mark = lines((h, w), [np.array([a, b])], [1.0])
            ink = np.array([0.04, 0.04, 0.05]) if k % 2 == 0 else np.array([0.05, 0.10, 0.35])
            alb = alb + (ink - alb) * (rng.uniform(0.3, 0.6) * mark)[..., None]
        return srgb8(alb)

    def cork(self, size=(0.9, 0.9), res=0.001):
        """Cork board: granules of 1-2 mm in three tones, a few pin holes."""
        rng = self.rng(5)
        w, h = round(size[0] / res), round(size[1] / res)
        g = noise((h, w), 1.2, rng, 2)
        alb = np.array([0.40, 0.21, 0.09]) * (1 + 0.25 * g + 0.08 * noise((h, w), 30, rng, 1))[..., None]
        holes = blur((rng.random((h, w)) < 0.0004).astype(np.float32), 0.6) * 6
        return srgb8(alb * (1 - 0.6 * np.clip(holes, 0, 1))[..., None])


@wp.kernel
def ink_albedo(F: wp.array2d(dtype=wp.vec3), S: wp.array2d(dtype=float), H: wp.array2d(dtype=wp.vec3),
               G: wp.array2d(dtype=wp.vec3), od: wp.array2d(dtype=wp.vec3), paint: wp.array2d(dtype=wp.vec3),
               lut: wp.array(dtype=wp.uint8), out: wp.array3d(dtype=wp.uint8)):
    """The window's albedo (sRGB8) from the fields: G the ghosts, ``od`` the face's static OD."""
    r, c = wp.tid()
    a = F[r, c] * (1.0 + 0.15 * S[r, c]) + H[r, c] + G[r, c] + od[r, c]
    p = paint[r, c]
    for k in range(3):
        out[r, c, k] = lut[wp.clamp(int(p[k] * wp.exp(-a[k]) * 4095.0), 0, 4095)]


class InkLive:
    """The ink field window's albedo (RGB8 sRGB) recomputed whole on the GPU from the field, and the felt's face."""

    def __init__(self, L, tex, field):
        self.L, self.field, self.device = L, field, field.device
        self.rows, self.cols = field.shape
        st = tex.field_static(field.shape)
        v3 = lambda x: wp.array(np.ascontiguousarray(x, np.float32), dtype=wp.vec3, device=self.device)  # noqa: E731
        self.od, self.paint = v3(st["od"]), v3(PAINT * st["tone"])
        self.lut = wp.array(_LUT, dtype=wp.uint8, device=self.device)
        self.out = wp.zeros((self.rows, self.cols, 3), dtype=wp.uint8, device=self.device)
        self.felt = InkFelt(L)

    def board(self):
        f = self.field
        wp.launch(ink_albedo, dim=(self.rows, self.cols), device=self.device, inputs=[
            f.F, f.S, f.H, f.G, self.od, self.paint, self.lut, self.out])
        return self.out.numpy()

    def felt_face(self):
        return self.felt.paint(self.field.load.numpy())


class InkFelt(FeltFace):
    """Each cell's ink darkens the clean felt towards near black in the hue of the inks it holds: albedo = clean
    exp(-K beta hue), beta = min(mean(load) / FELT_DARK, 1), hue = load / mean(load), K so a full black-loaded felt
    is FELT_BLACK; fibre speckle."""

    def __init__(self, L, seed=0):
        super().__init__(L)
        rng = np.random.default_rng(seed)
        self.clean = np.asarray(L.ERASER_LOOK["felt_albedo"], float)
        self.fibre = (1 + 0.12 * noise((self.h, self.w), 1.5, rng, 2))[..., None]
        self.k = float(np.log(self.clean.mean() / FELT_BLACK))

    def paint(self, load):
        from .ink import FELT_DARK

        load = self.cells(load)
        mean = load.mean(-1, keepdims=True)
        dark = np.minimum(mean / FELT_DARK, 1.0) * load / np.maximum(mean, 1e-6)
        img = resize(dark, (self.h, self.w))
        return srgb8(self.clean * np.exp(-self.k * img * self.fibre))
