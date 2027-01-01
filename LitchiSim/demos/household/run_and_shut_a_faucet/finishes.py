"""Procedural finishes for the faucet film. Maps are written beside the film layer, in metres."""

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from pxr import Sdf, UsdShade
from scipy import fft
from scipy.spatial import cKDTree

from litchisim.render.finish import encoded, normal_map, save_map
from litchisim.render.ovrtx.film import omni_surface

TILE = np.array([0.151, 0.075])  # joint spacing of the simulated backsplash
WALL = TILE * 8
STONE = 0.72
ENAMEL = 0.30
METAL = 0.11
SHELL = 0.09
CLOTH = 0.05
TIMBER = np.array([0.24, 0.06])
LABEL = np.array([0.203, 0.0546])  # once around the soap bottle


def noise(shape, size, seed):
    """Tileable zero-mean noise with unit variance; ``size`` is a feature size in pixels, or one per axis."""
    sy, sx = np.broadcast_to(size, 2)
    white = np.random.default_rng(seed).standard_normal(shape, dtype=np.float32)
    fy, fx = fft.fftfreq(shape[0])[:, None], fft.rfftfreq(shape[1])[None]
    spectrum = fft.rfft2(white, workers=-1) * np.exp(-2 * ((fy * sy) ** 2 + (fx * sx) ** 2))
    spectrum[0, 0] = 0
    x = fft.irfft2(spectrum, s=shape, workers=-1)
    return (x / x.std()).astype(np.float32)


def ramp(x, low, high):
    t = np.clip((x - low) / (high - low), 0, 1)
    return t * t * (3 - 2 * t)


def tint(base, weight):
    """Scale a linear colour by an image of weights."""
    return np.asarray(base, np.float32) * weight[..., None]


def blend(a, b, mask):
    return a + (np.asarray(b, np.float32) - a) * mask[..., None]


class Finishes:
    def __init__(self, stage, directory, root="/Kitchen/Finishes"):
        self.stage, self.directory, self.root = stage, Path(directory), root
        self.directory.mkdir(parents=True, exist_ok=True)

    def surface(self, name, **inputs):
        """An OmniSurface whose map paths stay relative to the film layer."""
        material = omni_surface(self.stage, f"{self.root}/{name}", **inputs)
        shader = UsdShade.Shader.Get(self.stage, f"{self.root}/{name}/Surface")
        for key, value in inputs.items():
            if isinstance(value, Path):
                relative = f"./{self.directory.name}/{value.name}"
                shader.GetInput(key).Set(Sdf.AssetPath(relative))
        return material

    def maps(self, name, *, color=None, rough=None, height=None, pitch=1.0):
        """Save linear colour, roughness and a height field in metres as shader inputs."""
        found = {}
        if color is not None:
            found["diffuse_reflection_color_image"] = save_map(
                self.directory / f"{name}_color.png", encoded(color)
            )
        if rough is not None:
            found["specular_reflection_roughness_image"] = save_map(
                self.directory / f"{name}_rough.png", rough
            )
        if height is not None:
            found["geometry_normal_image"] = save_map(
                self.directory / f"{name}_normal.png",
                normal_map(height, pitch, wrap=True),
            )
        return found

    def glazed_tile(self):
        """Hand-pressed glaze: one tone per tile, thin at the edges, pooled in the hollows."""
        shape = (2048, 4096)
        rng = np.random.default_rng(12)
        v, u = np.meshgrid(
            (np.arange(shape[0]) + 0.5) / shape[0] * 8,
            (np.arange(shape[1]) + 0.5) / shape[1] * 8,
            indexing="ij",
        )
        row, col = v.astype(int), u.astype(int)
        edge = np.minimum(
            np.minimum(u % 1, 1 - u % 1) * TILE[0],
            np.minimum(v % 1, 1 - v % 1) * TILE[1],
        )
        pool = noise(shape, 90, 1)
        tone = rng.normal(0, 0.12, (8, 8))[row, col] + 0.07 * pool + 0.03 * noise(shape, 14, 2)
        color = tint([0.170, 0.245, 0.200], np.exp(tone))
        warm = rng.uniform(0, 0.35, (8, 8))[row, col]
        color = blend(color, [0.225, 0.250, 0.175], warm)
        thin = np.exp(-((edge - 0.0009) / 0.0011)) * (0.7 + 0.25 * noise(shape, 20, 3))
        color = blend(color, [0.310, 0.320, 0.250], np.clip(thin, 0, 0.75))
        pin = ramp(noise(shape, 2.2, 4), 3.0, 3.8)
        color = blend(color, [0.045, 0.055, 0.045], pin * 0.7)
        rough = 0.085 + 0.03 * ramp(noise(shape, 130, 5), 0, 2) + 0.10 * ramp(noise(shape, 45, 6), 1.1, 2.6)
        height = 5.5e-5 * pool + 5e-6 * noise(shape, 16, 7) - 2.5e-5 * pin
        return self.surface(
            "GlazedTile",
            specular_reflection_ior=1.52,
            **self.maps("tile", color=color, rough=rough, height=height, pitch=WALL[0] / shape[1]),
        )

    def terrazzo(self):
        """Honed terrazzo with marble chips in a warm binder; a few dried mineral rings."""
        n = 3072
        pitch = STONE / n
        rng = np.random.default_rng(31)
        seeds = rng.random((26000, 2)) * n
        y, x = np.indices((n, n), dtype=np.float32)
        wobble = [1.6 * noise((n, n), 14, 40 + i) for i in range(2)]
        query = np.stack([(y + wobble[0]) % n, (x + wobble[1]) % n], -1)
        near, cell = cKDTree(seeds, boxsize=n).query(query.reshape(-1, 2), k=2, workers=-1)
        gap = np.diff(near, axis=1).reshape(n, n)
        cell = cell[:, 0].reshape(n, n)
        kind = rng.choice(7, len(seeds), p=[0.34, 0.20, 0.16, 0.11, 0.08, 0.06, 0.05])[cell]
        size = rng.uniform(1.2, 6.5, len(seeds))[cell]
        palette = np.array(
            [
                [0.225, 0.200, 0.168],
                [0.345, 0.315, 0.270],
                [0.165, 0.147, 0.125],
                [0.120, 0.117, 0.108],
                [0.450, 0.425, 0.375],
                [0.215, 0.130, 0.078],
                [0.060, 0.066, 0.060],
            ],
            np.float32,
        )
        binder = tint(palette[0], 1 + 0.05 * noise((n, n), 60, 44) + 0.06 * noise((n, n), 1.6, 45))
        chip = ramp(gap, size, size + 1.4) * (kind > 0)
        tone = 1 + rng.normal(0, 0.10, len(seeds))[cell] + 0.05 * noise((n, n), 5, 46)
        color = blend(binder, palette[kind] * tone[..., None], chip)
        wear = ramp(noise((n, n), 260, 47), 0.2, 2.2)
        color *= (1 - 0.10 * wear)[..., None]
        rough = 0.36 - 0.07 * chip + 0.05 * noise((n, n), 120, 48) + 0.03 * noise((n, n), 3, 49)
        pits = ramp(noise((n, n), 3.0, 50), 2.9, 3.6) * (1 - chip)
        color *= (1 - 0.45 * pits)[..., None]
        height = 2.5e-6 * noise((n, n), 4, 51) - 6e-5 * pits
        return self.surface(
            "Terrazzo",
            specular_reflection_ior=1.5,
            **self.maps("stone", color=color, rough=rough, height=height, pitch=pitch),
        )

    def enamel(self):
        """Vitreous enamel: deep green glass over steel, orange peel, wiped streaks and fine flecks."""
        n = 2048
        cloud = noise((n, n), 240, 60)
        color = tint([0.025, 0.076, 0.062], np.exp(0.05 * cloud + 0.04 * noise((n, n), 30, 61)))
        fleck = ramp(noise((n, n), 1.7, 62), 3.1, 3.9)
        color = blend(color, [0.16, 0.24, 0.20], 0.6 * fleck)
        haze = ramp(noise((n, n), (28, 150), 63), 0.8, 2.6)
        rough = 0.060 + 0.045 * haze + 0.010 * noise((n, n), 60, 64)
        height = 1.7e-6 * noise((n, n), 7, 65) + 6.0e-6 * noise((n, n), 80, 66)
        return self.surface(
            "Enamel",
            specular_reflection_ior=1.54,
            **self.maps("enamel", color=color, rough=rough, height=height, pitch=ENAMEL / n),
        )

    def chrome(self):
        """Polished chrome with wiped film, dried mineral dots and faint polishing lines."""
        n = 2048
        film = ramp(noise((n, n), (120, 45), 70), 0.0, 2.4)
        smear = ramp(noise((n, n), (70, 9), 71), 0.8, 2.8)
        dot = ramp(noise((n, n), 7, 72), 2.7, 3.2)
        ring = np.clip(dot * (1 - ramp(noise((n, n), 7, 72), 3.1, 3.5)), 0, 1)
        rough = 0.060 + 0.055 * film + 0.085 * smear + 0.22 * ring
        color = tint([0.640, 0.650, 0.660], 1 - 0.03 * film - 0.10 * ring)
        height = 2.2e-7 * noise((n, n), (2, 60), 73) + 1.6e-6 * noise((n, n), 90, 74)
        return self.surface(
            "Chrome",
            metalness=1.0,
            **self.maps("chrome", color=color, rough=rough, height=height, pitch=METAL / n),
        )

    def shell(self, name, base, rough, *, metal=0.0, seed=80):
        """Moulded or bead-blasted robot covers: fine grain with handling marks."""
        n = 1536
        grime = ramp(noise((n, n), 150, seed), 0.4, 2.4)
        rub = ramp(noise((n, n), (60, 12), seed + 1), 1.5, 3.0)
        color = tint(base, 1 - 0.07 * grime - 0.05 * rub)
        gloss = rough + 0.05 * grime - 0.10 * rub + 0.02 * noise((n, n), 5, seed + 2)
        height = 1.1e-6 * noise((n, n), 2.6, seed + 3)
        return self.surface(
            name,
            metalness=metal,
            specular_reflection_ior=1.47,
            **self.maps(name.lower(), color=color, rough=gloss, height=height, pitch=SHELL / n),
        )

    def timber(self):
        """Oiled beech, grain along the first axis."""
        shape = (512, 2048)
        grain = noise(shape, (5, 420), 90)
        ray = ramp(noise(shape, (1.6, 26), 91), 1.3, 2.6)
        color = tint([0.430, 0.255, 0.125], np.exp(0.16 * grain + 0.05 * noise(shape, (2, 90), 92) - 0.35 * ray))
        rough = 0.46 + 0.05 * grain + 0.10 * ray
        height = 6e-6 * noise(shape, (1.5, 70), 93) - 1.2e-5 * ray
        return self.surface(
            "Timber",
            **self.maps("timber", color=color, rough=rough, height=height, pitch=TIMBER[0] / shape[1]),
        )

    def linen(self, name="Linen", base=(0.560, 0.505, 0.405)):
        """Plain weave with slubs; warp and weft run along the texture axes."""
        n, threads = 1024, 56
        y, x = np.indices((n, n)) * threads / n
        x = x + 0.10 * noise((n, n), (90, 8), 100)
        y = y + 0.10 * noise((n, n), (8, 90), 101)
        over = (np.floor(x) + np.floor(y)) % 2
        warp = np.sin(np.pi * (x % 1)) * (0.45 + 0.55 * np.where(over, np.sin(np.pi * (y % 1)), 0.0))
        weft = np.sin(np.pi * (y % 1)) * (0.45 + 0.55 * np.where(over, 0.0, np.sin(np.pi * (x % 1))))
        cloth = np.maximum(warp, weft)
        color = tint(base, 0.62 + 0.42 * cloth + 0.05 * noise((n, n), (3, 60), 102))
        return self.surface(
            name,
            diffuse_reflection_roughness=0.6,
            specular_reflection_weight=0.25,
            specular_reflection_roughness=0.7,
            **self.maps(name.lower(), color=color, height=1.5e-4 * cloth, pitch=CLOTH / n),
        )

    def label(self):
        """Uncoated paper label printed in one ink, with a little soap staining at the lower edge."""
        shape = (1024, 3808)
        ink = Image.new("L", shape[::-1], 0)
        draw = ImageDraw.Draw(ink)
        for centre in (shape[1] * 0.25, shape[1] * 0.75):
            for text, y, size in (
                ("HAND SOAP", 310, 160),
                ("olive & bay leaf", 500, 100),
                ("250 ml", 790, 84),
            ):
                draw.text((centre, y), text, 255, ImageFont.load_default(size), anchor="mm", stroke_width=size // 28)
            draw.line((centre - 330, 640, centre + 330, 640), 255, 10)
            draw.rectangle((centre - 560, 90, centre + 560, 930), outline=255, width=9)
        ink = np.asarray(ink, np.float32) / 255 * (0.93 + 0.05 * noise(shape, 3, 110))
        rows = np.linspace(0, 1, shape[0], dtype=np.float32)[:, None]
        stain = ramp(rows + 0.05 * noise(shape, 90, 111), 0.88, 1.06)
        color = tint([0.560, 0.525, 0.440], 1 + 0.025 * noise(shape, 4, 112) - 0.22 * stain)
        color = blend(color, [0.030, 0.050, 0.042], np.clip(ink, 0, 1))
        return self.surface(
            "Label",
            specular_reflection_weight=0.3,
            specular_reflection_roughness=0.62,
            **self.maps("label", color=color, height=3e-6 * noise(shape, 5, 113), pitch=LABEL[0] / shape[1]),
        )
