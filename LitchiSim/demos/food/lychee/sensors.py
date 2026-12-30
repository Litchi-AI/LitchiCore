"""What the fingertips feel while they squeeze: each pad's optical tactile image and the force on each finger.

Every Sharpa Wave fingertip has a camera that watches the inside of its soft pad. The record (``record.py``) keeps
every contact force the solver applied to the hands, where it applied it, and the hands' poses. From those:

* A finger's force is the sum of its contacts' reactions, averaged over a tactile frame (1/30 s).
* The pad's load comes from the repository's particle tactile adapter (``MPMTactileSensor``) with the Sharpa Wave
  preset: every contact spreads onto the pad's taxel grid as traction.
* The lychee's tubercles are finer than the solve's rind. The relief the film gives the skin (``skin.py``) carries the
  pad's pressure on their tips, as a bed of springs with the preset's normal stiffness would, keeping the local load.
* The gel spreads the indentation by the preset's spatial response. The image is the gel lit from three sides by
  coloured lights, and the markers printed in it move with the pad's sideways load, borne where it presses.
"""
from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.interpolate import interp1d
from scipy.ndimage import binary_dilation, gaussian_filter, uniform_filter1d
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
import warp as wp

from litchisim.engine.contact import ParticleBoundaryContactBatch
from litchisim.sensor import MPMTactileSensor, fit_tactile_surface_grid
from litchisim.sensor.presets import create_sensor_group

from .hands import FINGERS, SIDES, Robot
from .skin import sample

PADS = [(side, finger) for side in SIDES for finger in ("thumb", "index", "middle")]
RATE = 30.0                     # tactile frames a second: the Sharpa Wave's processed stream
SPREAD_M = 5.0e-4               # a contact's traction patch on the pad: about half the rind's node spacing
MARKER_PITCH_M, MARKER_RADIUS_M = 1.4e-3, 2.2e-4


class _Contacts:
    """The recorded contacts of one tactile frame, as a contact source for the particle tactile adapter."""

    def __init__(self, hands, device):
        self.boundary_body_index = wp.array(np.arange(hands, dtype=np.int32), dtype=wp.int32, device=device)
        self.batch = None

    def collect_boundary_contacts(self, state):
        return self.batch


class Fingertips:
    """The record's contacts read by the six fingertip pads that hold the fruit."""

    def __init__(self, record: dict, mounts: dict, relief: np.ndarray, device: str = 'cuda:0'):
        self.r, self.relief, self.device = record, relief, wp.get_device(device)
        names = [str(n) for n in record['hand_names']]
        robot = Robot(mounts)
        units = [f'{side}_sharpa_{zone}_patch' for side in SIDES for zone in FINGERS]
        template = create_sensor_group('sharpa_wave', units, sample_hz=RATE).unit(units[0]).grid
        # the grid's normal points out of the pad, the load into it: count the load's size
        template = replace(template, rigid_contact_model='auto', contact_spread_sigma_m=SPREAD_M,
                           contact_spread_radius_m=3.0 * SPREAD_M, bidirectional=True)
        self.solid, self.grids, self.masks, self.upright = {}, {}, {}, {}
        for side, finger in PADS:
            name = f'{side}_{finger}_elastomer'
            k = names.index(name)
            _, _, _, vertices, faces = robot.solids[k]
            _, _, normal = robot.pads[side, finger]
            grid = fit_tactile_surface_grid(vertices, normal, template)
            self.solid[side, finger], self.grids[name] = k, grid
            self.masks[side, finger] = _outline(grid, vertices, faces)
            tip = -np.asarray(grid.origin_local_m) @ np.array([grid.u_axis_local, grid.v_axis_local]).T
            self.upright[side, finger] = tip                 # towards the joint, in the grid's (u, v)
        self.fingers = {(side, finger): np.array([i for i, n in enumerate(names) if n.startswith(f'{side}_{finger}_')])
                        for side, finger in PADS}
        self.source = _Contacts(len(names), self.device)
        effectors = [SimpleNamespace(name=f'{s}_{f}_elastomer', _body_index=self.solid[s, f]) for s, f in PADS]
        self.sensor = MPMTactileSensor(self.source, effectors, grid_config=self.grids)
        self.dt = float(np.median(np.diff(record['times'])))
        self.forces = self._forces()

    # ------------------------------------------------------------------ forces
    def _forces(self):
        """(samples, pads, 3) world force of the fruit on each finger, averaged over a tactile frame."""
        r = self.r
        start, hand, force = r['contact_start'], r['contact_hand'], r['contact_f']
        owner = np.full(len(r['hand_names']), -1)
        for p, key in enumerate(PADS):
            owner[self.fingers[key]] = p
        sample = np.repeat(np.arange(len(start) - 1), np.diff(start))
        mine = owner[hand] >= 0
        out = np.zeros((len(start) - 1, len(PADS), 3))
        np.add.at(out, (sample[mine], owner[hand[mine]]), -force[mine])
        return uniform_filter1d(out, max(1, round(1.0 / RATE / self.dt)), axis=0, mode='nearest')

    # ------------------------------------------------------------------ images
    def images(self, t):
        """The six pads' tactile images (RGB, 0..1, rows towards the fingertip) at time t (s)."""
        r, dt = self.r, self.dt
        first = int(np.clip(round((t - 0.5 / RATE) / dt), 0, len(r['times']) - 1))
        last = int(np.clip(round((t + 0.5 / RATE) / dt), first + 1, len(r['times'])))
        self.sensor.begin_frame()
        for k in range(first, last):
            a, b = r['contact_start'][k], r['contact_start'][k + 1]
            impulse = -r['contact_f'][a:b] * dt                    # on the hand
            self.source.batch = ParticleBoundaryContactBatch(
                impulse_world_ns=wp.array(impulse, dtype=wp.vec3, device=self.device),
                position_world_m=wp.array(r['contact_x'][a:b], dtype=wp.vec3, device=self.device),
                boundary_ids=wp.array(r['contact_hand'][a:b].astype(np.int32), dtype=wp.int32, device=self.device),
                boundary_body_index=self.source.boundary_body_index)
            state = SimpleNamespace(body_q=wp.array(r['hand_pose'][k], dtype=wp.transform, device=self.device))
            self.sensor.accumulate(state)
        self.sensor.end_frame(dt * (last - first), state)
        field = self.sensor.field_reading()
        middle = (first + last) // 2
        return [self._image(p, key, field, middle) for p, key in enumerate(PADS)]

    def _image(self, p, key, field, k):
        name = f'{key[0]}_{key[1]}_elastomer'
        grid = self.grids[name]
        area = field.taxel_area_m2[p]
        smooth = np.clip(field.pressure_Pa[p], 0.0, None)
        load = field.force_grid_N[p].reshape(grid.height, grid.width, -1)[..., :2].sum(axis=(0, 1))
        pressure = self._on_tubercles(key, grid, smooth, k)
        u0, u1, v0, v1 = grid.uv_bounds_m
        pitch = np.array([(v1 - v0) / (grid.height - 1), (u1 - u0) / (grid.width - 1)])     # rows, columns
        blur = grid.spatial_response_sigma_m / pitch
        depth = gaussian_filter(pressure / grid.normal_stiffness_pa_per_m, blur)
        # The markers sit inside the gel and follow its shear: the pad's net load along its surface, borne where it
        # presses (the pad is curved, so a taxel's own sideways load is mostly the slope of its surface)
        borne = smooth / max(float((smooth * area).sum()), 1e-12)
        moved = np.stack([gaussian_filter(load[a] * borne / grid.shear_stiffness_pa_per_m, 3.0 * blur)
                          for a in range(2)], -1)
        return self.oriented(key, _lit(depth, moved, pitch, self.masks[key]), pitch * (grid.height - 1, grid.width - 1))

    def oriented(self, key, image, size):
        """A pad's image and its size (m) as the camera inside the finger sees it, turned so the fingertip is up and
        the finger runs down the image. The grid's u (columns) and v (rows) make its outward normal (u x v), so the
        image as laid out is seen from inside; it is only ever turned, never mirrored."""
        du, dv = self.upright[key]
        if abs(du) > abs(dv):                           # the joint lies along the rows: a quarter turn
            return np.rot90(image, -1 if du > 0 else 1), size[::-1]
        return (image[::-1, ::-1] if dv < 0 else image), size

    def _on_tubercles(self, key, grid, smooth, k):
        """The pad's pressure carried by the tips of the tubercles under it, keeping the local load."""
        touched = smooth > 1.0e-3 * max(float(smooth.max()), 1.0)
        if not touched.any():
            return np.zeros_like(smooth)
        height = self._relief_under(key, grid, k)
        region = binary_dilation(touched, iterations=8)
        top = float(np.percentile(height[region], 99.5))
        approach = np.linspace(0.0, 3.0e-3, 600)
        carried = np.array([np.clip(height[region] - top + a, 0.0, None).mean() for a in approach])
        need = interp1d(carried, approach, bounds_error=False, fill_value=(0.0, approach[-1]))(
            smooth / grid.normal_stiffness_pa_per_m)
        return np.where(touched, grid.normal_stiffness_pa_per_m * np.clip(height - top + need, 0.0, None), 0.0)

    def _relief_under(self, key, grid, k):
        """Height (m) of the rind's relief under every taxel: the rind there, taken back to its rest shape."""
        r = self.r
        pose = r['hand_pose'][k, self.solid[key]]
        turn = Rotation.from_quat(pose[3:])
        u = np.linspace(*grid.uv_bounds_m[:2], grid.width)
        v = np.linspace(*grid.uv_bounds_m[2:], grid.height)
        uu, vv = np.meshgrid(u, v)
        local = (np.asarray(grid.origin_local_m) + uu[..., None] * np.asarray(grid.u_axis_local)
                 + vv[..., None] * np.asarray(grid.v_axis_local))
        world = turn.apply(local.reshape(-1, 3)) + pose[:3]
        rind, rest = r['rind_x'][k], r['rind_rest']
        distance = np.linalg.norm(rind - world.mean(axis=0), axis=1)
        near = distance < 0.012
        if 'rind_interface_nodes' in r:
            # The closest material patch may now be on either side of the initial x plane.
            near &= np.linalg.norm(rest - rest[distance.argmin()], axis=1) < 0.012
        else:
            near &= (rest[:, 0] > 0) == (key[0] == 'right')
        if near.sum() < 8:
            return np.zeros(uu.shape)
        # the rind under a pad hardly bends: one affine map takes it back to rest
        a = np.c_[rind[near], np.ones(near.sum())]
        back, *_ = np.linalg.lstsq(a, rest[near], rcond=None)
        at_rest = np.c_[world, np.ones(len(world))] @ back
        directions = at_rest / np.linalg.norm(at_rest, axis=1, keepdims=True)
        return sample(self.relief, directions).reshape(uu.shape)


def _outline(grid, vertices, faces):
    """The pad's outline as its camera sees it: all its faces, projected onto the taxel grid and softened."""
    axes = np.array([grid.u_axis_local, grid.v_axis_local, grid.normal_axis_local])
    x = (vertices - np.asarray(grid.origin_local_m)) @ axes.T
    tri = x[faces]
    u0, u1, v0, v1 = grid.uv_bounds_m
    px = np.stack([(tri[..., 0] - u0) / (u1 - u0) * (grid.width - 1),
                   (tri[..., 1] - v0) / (v1 - v0) * (grid.height - 1)], -1)
    image = Image.new('L', (grid.width, grid.height), 0)
    draw = ImageDraw.Draw(image)
    for t in px:
        draw.polygon([tuple(c) for c in t], fill=255)
    return gaussian_filter(np.asarray(image, np.float32) / 255.0, 2.0)


def _lit(depth, moved, pitch, mask):
    """The gel as its camera sees it: pressed in by ``depth`` (m), lit by red, green and blue lights from three sides,
    with dark markers displaced by ``moved`` (m, along the grid's axes)."""
    h, w = depth.shape
    dv, du = np.gradient(depth, *pitch)
    normal = np.dstack([-du, -dv, np.ones_like(depth)])
    normal /= np.linalg.norm(normal, axis=-1, keepdims=True)
    lights = []
    for azimuth in (90.0, 210.0, 330.0):
        a, e = np.radians(azimuth), np.radians(28.0)
        lights.append([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])
    lights = np.array(lights)
    shade = np.clip(normal @ lights.T, 0.0, None) / lights[:, 2]     # each light on the gel, 1 where unloaded
    yy, xx = np.mgrid[0:h, 0:w]
    across = np.stack([np.clip(1.0 - np.hypot(xx / w - 0.5 - 0.6 * l[0], yy / h - 0.5 - 0.6 * l[1]), 0.0, 1.0)
                       for l in lights], -1)
    base = np.array([0.56, 0.53, 0.58]) + 0.14 * (across - across.mean(axis=(0, 1)))
    image = base * (0.5 + 0.5 * shade)
    # markers: a printed grid, each dot carried by the gel under it
    size = np.array([h - 1, w - 1]) * pitch
    rows, columns = (np.arange(MARKER_PITCH_M / 2, extent, MARKER_PITCH_M) for extent in size)
    centres = np.stack(np.meshgrid(rows, columns, indexing='ij'), -1).reshape(-1, 2)
    at = np.round(centres / pitch).astype(int)
    centres = centres + moved[at[:, 0], at[:, 1]][:, ::-1]
    gap = cKDTree(centres).query(np.c_[yy.ravel() * pitch[0], xx.ravel() * pitch[1]])[0].reshape(h, w)
    dot = np.clip((MARKER_RADIUS_M + 0.5 * pitch.mean() - gap) / pitch.mean(), 0.0, 1.0)[..., None]
    image = image * (1.0 - 0.78 * dot)
    image += np.random.default_rng(int(depth.sum() * 1e9) % 2 ** 32).normal(0.0, 0.006, image.shape)
    edge = mask[..., None]
    return np.clip(image * edge + 0.03 * (1.0 - edge), 0.0, 1.0)


# ---------------------------------------------------------------------------------------------------- the dashboard
CANVAS, SURFACE = (17, 18, 20), (25, 25, 25)
INK, MUTED, RULE = (239, 239, 239), (156, 156, 156), (58, 58, 60)
SERIES = {'thumb': '#338ced', 'index': '#e76624', 'middle': '#00a888'}      # categorical slots 1-3, dark mode
FILM = (40, 40, 1280, 720)                                                  # x, y, width, height
PLOT = (610, 230)


def _font(size, bold=False):
    from matplotlib import font_manager
    face = font_manager.FontProperties(family='DejaVu Sans', weight='bold' if bold else 'normal')
    return ImageFont.truetype(font_manager.findfont(face), size)


def _rgb(colour):
    return tuple(int(colour[i:i + 2], 16) for i in (1, 3, 5))


def _plots(tips, span, crack):
    """Each hand's finger forces against time, bright and dimmed, and the map from (t, N) to their pixels."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    t = tips.r['times']
    size = np.linalg.norm(tips.forces, axis=-1)
    top = 5.0 * np.ceil(size.max() * 1.05 / 5.0)
    out = {}
    for side in SIDES:
        images = []
        for alpha in (1.0, 0.22):
            fig = plt.figure(figsize=(PLOT[0] / 100, PLOT[1] / 100), dpi=100, facecolor=np.array(SURFACE) / 255)
            ax = fig.add_axes([0.075, 0.15, 0.9, 0.8], facecolor=np.array(SURFACE) / 255)
            for p, (s, finger) in enumerate(PADS):
                if s == side:
                    ax.plot(t, size[:, p], color=SERIES[finger], lw=1.45, alpha=alpha, solid_capstyle='round')
            if crack is not None:
                ax.axvline(crack, color=np.array(MUTED) / 255, lw=0.9, ls=(0, (3, 3)), alpha=0.8)
            ax.set_xlim(*span)
            ax.set_ylim(0, top)
            ax.yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(5.0))
            ax.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter('%d'))
            ax.grid(axis='y', color=np.array(RULE) / 255, lw=0.6)
            ax.tick_params(colors=np.array(MUTED) / 255, labelsize=9.5, length=0)
            for name, spine in ax.spines.items():
                spine.set_visible(name == 'bottom')
                spine.set_color(np.array(RULE) / 255)
            ax.set_xlabel('time (s)', color=np.array(MUTED) / 255, fontsize=9.5, labelpad=2)
            fig.canvas.draw()
            images.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()))
            plt.close(fig)

        def to_pixel(time, force, data=ax.transData):
            x, y = data.transform((time, force))
            return float(x), PLOT[1] - float(y)
        out[side] = (*images, to_pixel)
    return out


def dashboard(pictures, times, speeds, tips: Fingertips, crack=None):
    """Film frames beside what the fingertips feel: ``pictures`` (graded film frames) at record ``times`` (s), played
    at ``speeds``. Yields 1920 x 1080 frames."""
    span = (float(times.min()), float(times.max()))
    plots = _plots(tips, span, crack)
    big, small, label, value, note = _font(26, True), _font(17), _font(18), _font(18, True), _font(13)
    for picture, t, speed in zip(pictures, times, speeds, strict=True):
        canvas = Image.new('RGB', (1920, 1080), CANVAS)
        draw = ImageDraw.Draw(canvas)
        x0, y0, w, h = FILM
        canvas.paste(Image.fromarray(picture).resize((w, h), Image.LANCZOS), (x0, y0))
        clock = f'{t:4.2f} s' + (f'   {speed:g}\u00d7 speed' if speed != 1.0 else '')
        box = draw.textbbox((0, 0), clock, font=label)
        draw.rounded_rectangle((x0 + 16, y0 + h - 52, x0 + 40 + box[2], y0 + h - 16), 8, fill=(10, 10, 12))
        draw.text((x0 + 28, y0 + h - 46), clock, font=label, fill=INK)
        k = int(np.clip(round(t / tips.dt), 0, len(tips.forces) - 1))
        now = np.linalg.norm(tips.forces[k], axis=-1)
        # forces
        for i, side in enumerate(SIDES):
            px, py = x0 + i * (PLOT[0] + 60), y0 + h + 34
            draw.text((px + 6, py), f'{side.capitalize()} hand', font=value, fill=INK)
            draw.text((px + 126, py + 1), 'force on each finger, N', font=small, fill=MUTED)
            lx = px + PLOT[0] - 14
            for finger in ('middle', 'index', 'thumb'):
                lx -= draw.textbbox((0, 0), finger.capitalize(), font=small)[2]
                draw.text((lx, py + 1), finger.capitalize(), font=small, fill=MUTED)
                lx -= 16
                draw.ellipse((lx, py + 7, lx + 10, py + 17), fill=_rgb(SERIES[finger]))
                lx -= 18
            bright, dim, to_pixel = plots[side]
            area = (px, py + 30)
            canvas.paste(dim, area)
            x, baseline = to_pixel(t, 0.0)
            cursor = int(round(x))
            canvas.paste(bright.crop((0, 0, cursor, PLOT[1])), area)
            draw.line((area[0] + cursor, area[1] + 8, area[0] + cursor, area[1] + baseline), fill=MUTED, width=1)
            for p, (s, finger) in enumerate(PADS):
                if s == side:
                    cx, cy = to_pixel(t, now[p])
                    cx, cy = area[0] + cx, area[1] + cy
                    draw.ellipse((cx - 6, cy - 6, cx + 6, cy + 6), fill=SURFACE)
                    draw.ellipse((cx - 4, cy - 4, cx + 4, cy + 4), fill=_rgb(SERIES[finger]))
            if crack is not None:
                cx = area[0] + to_pixel(crack, 0.0)[0]
                draw.text((cx - 6 - draw.textbbox((0, 0), 'rind cracks', font=note)[2], area[1] + 4), 'rind cracks',
                          font=note, fill=MUTED)
        # tactile images
        rx = x0 + w + 50
        draw.text((rx, y0 - 2), 'Fingertip tactile images', font=big, fill=INK)
        draw.text((rx, y0 + 34), 'simulated camera pads of the Sharpa Wave hand', font=small, fill=MUTED)
        for i, side in enumerate(SIDES):
            cx = rx + 127 + i * 256
            head = f'{side.capitalize()} hand'
            draw.text((cx - draw.textbbox((0, 0), head, font=label)[2] / 2, y0 + 78), head, font=label, fill=MUTED)
        for p, ((side, finger), (image, size)) in enumerate(zip(PADS, tips.images(t))):
            row, column = p % 3, p // 3
            scale = min(200 / size[1], 250 / size[0])
            tw, th = int(round(size[1] * scale)), int(round(size[0] * scale))
            cx, top = rx + 127 + column * 256, y0 + 112 + row * 300
            tile = Image.fromarray((image * 255 + 0.5).astype(np.uint8)).resize((tw, th), Image.LANCZOS)
            left = int(cx - tw / 2)
            canvas.paste(tile, (left, top + (250 - th) // 2))
            draw.rectangle((left - 1, top + (250 - th) // 2 - 1, left + tw, top + (250 - th) // 2 + th), outline=RULE)
            ly = top + 260
            draw.ellipse((cx - 98, ly + 6, cx - 88, ly + 16), fill=_rgb(SERIES[finger]))
            draw.text((cx - 80, ly), finger.capitalize(), font=label, fill=INK)
            text = f'{now[p]:4.1f} N'
            draw.text((cx + 98 - draw.textbbox((0, 0), text, font=value)[2], ly), text, font=value, fill=INK)
        yield np.asarray(canvas)
