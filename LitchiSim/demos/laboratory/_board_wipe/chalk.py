"""Chalk on the board as concentration fields driven by the felt's measured cell forces.

Pixels: row 0 at the top. C: loose chalk; E: chalk in the pores; h: tooth in [0, 1]; take: wear
patches. Per felt cell (C mm^2): S loose on the fibre tips, L worked in, W stuck in its surface.
Per pixel under the felt, with cell pressure p (kPa), slip ds (mm), w = min(p/p_ref, 2),
tex = (0.7 + 0.6 h) dirt take, g = 1 + peaks (h - 1/2):
  pickup  C (1 - exp(-k_r eta max(p - p0, 0) ds g)) (1 - (S + L)/l_max), into S
  smear   S (1 - exp(-ds/lam_s)) w tex + k_s (L/l_max) w ds tex
  embed   eps smear w into E; E loses k_e eta max(p - p0, 0) ds
  spill   psi of the end strips' pickup, smear and rim leave past the ends (side lines)
  bow     bow of the leading strip's pickup rides ahead, settles below v_settle, drops
          when its bin stops leading (end piles)
  dust    phi of the pickup and S above s_shed fall off
S lags toward the trailing edge and sinks over lam_m: stain of it into W, the rest into L.
physics.WipePhysics feeds it the felt cell forces each tick and applies the felt's friction.
"""

import numpy as np
import warp as wp

from .field import (Felt, FieldBase, Grid, cell_value, felt_map, fibres, grooves, map_cell, pair, ramp_avg,
                    smooth_noise, smoothstep, value_noise)

MOTION = 8  # motion state: slip x, y (felt frame, mm), total force, leading side, drop -x, drop +x, |slip|, travel
EDGE = 4  # per long-side bin: leading side, |slip x| (mm), drop -x, drop +x (the felt turns: bins differ)


@wp.struct
class Wipe:
    k_r: float  # pickup per kPa mm of rub
    p0: float  # kPa below which nothing is picked up
    p_ref: float  # kPa, the nominal press
    l_max: float  # C mm^2 a felt cell holds (S + L)
    lam_s: float  # mm of slip over which loose felt chalk is laid back (the smear trail)
    lam_m: float  # mm of slip over which it sinks into the felt
    k_s: float  # haze of a full felt per mm of slip at p_ref
    psi: float
    spill_mm: float
    phi: float
    eps: float
    k_e: float
    edge_mm: float  # pressure falls to 0 over this rim of the felt
    bow: float
    shed: float
    pile_mm: float
    v_stop: float  # m/s below which an edge stops leading
    v_settle: float  # m/s below which the leading edge's bow wave settles onto the board
    settle: float  # share of the wave settling per tick when the edge is at rest
    taper_mm: float  # end piles thin out over this length toward the felt's corners
    coarse: float  # amplitude of the wide streaks, whose pattern changes over morph_mm of travel
    morph_mm: float
    morph_fine: float  # mm of travel over which a fibre line or a strip's dirt comes and goes
    stain: float  # share of the sinking loose chalk that stays in the felt's surface (W)
    cloud: float  # amplitude of the board's wear patches in the chalk it takes back (take)
    cloud_mm: float
    drift: float  # share of the slip by which loose felt chalk lags toward the trailing edge
    release_dust: float  # share of what is dragged off the trailing edge that falls as dust
    trail: float  # extra lay-back of loose chalk at the trailing edge (fibres springing free), over
    trail_mm: float  # a zone a few ticks of slip wide (narrower aliases into lines across the motion)
    clumps: float  # how much end piles break into clumps (board patches of clump_mm)
    clump_mm: float
    s_shed: float  # loose felt chalk (C) above which the felt sheds the excess as dust, over
    lam_shed: float  # this many mm of slip
    peaks: float  # pickup grows by peaks (h - 1/2) with the tooth h (the felt grips the peaks)
    rim: float  # what the felt's end faces shed past its ends, times psi, per mm of slip at a full felt
    spill_dust: float  # share of the spill past the felt's ends that falls as dust


# lam_s / lam_m: half of what the felt picks up is laid back, over a trail of about 2.5 cm. The
# spill past the felt's ends is a haze (spill_mm), not a ridge; the old board keeps k_s 0.022
# (chalk_board.OLD_K_S), so today's wiped bands read a little whiter.
PARAMS = dict(k_r=0.07, p0=0.15, p_ref=1.0, l_max=3000.0, lam_s=50.0, lam_m=55.0, k_s=0.032, psi=0.5,
              spill_mm=8.0, phi=0.05, eps=0.025, k_e=5e-4, edge_mm=1.5, bow=0.12, shed=0.12, pile_mm=8.0,
              v_stop=0.02, v_settle=0.25, settle=0.08, taper_mm=14.0, coarse=0.25, morph_mm=70.0,
              morph_fine=30.0, stain=0.35, cloud=0.6, cloud_mm=50.0, drift=0.5, release_dust=0.5, trail=0.8, trail_mm=14.0,
              clumps=0.4, clump_mm=18.0, s_shed=1.0, lam_shed=20.0, peaks=1.4, rim=0.04, spill_dust=0.25)
# Felt texture along its long side: amplitudes of the efficiency noise at 3 mm and 0.2-1 mm (fibre
# lines; the 22 mm wide streaks are PARAMS coarse, scaled by coarse here), worn grooves, the dirt
# of the strips (8 mm, fibre lines), per-cell efficiency.
TEXTURE = dict(mid=0.03, fine=0.08, grooves=1, groove_depth=0.25, dirt=0.25, dirt_fine=0.25, coarse=1.0, cell=0.0)
# Writing: a hard press reaches reach_max of the tooth, the chalk grows over depth_sat above
# the reach (grain and holes in the core); width is the round tip of strokes without their own.
WRITE = dict(a_w=4.0, reach_n=2.5, reach_max=0.82, depth_sat=0.4, eps_w=0.008, c_sat=4.0, width=0.0048)


@wp.func
def patches(seed: int, x: float, y: float, scale: float):
    """Two octaves of value noise in [0, 1] (scale and 0.4 scale) at face millimetres (x, y)."""
    return 0.7 * value_noise(seed, x / scale, y / scale) + 0.3 * value_noise(seed + 1, x / (0.4 * scale), y / (0.4 * scale))


@wp.func
def felt_pressure(force: wp.array(dtype=float), felt: Felt, xl: float, yl: float):
    """kPa at a felt point: bilinear between cell centres, clamped to the outer cells."""
    return cell_value(force, felt, xl, yl) / (felt.dx * felt.dy) * 0.001


@wp.kernel
def motion(
    now: wp.array(dtype=wp.transform), i_now: int, before: wp.array(dtype=wp.transform), i_before: int,
    force: wp.array(dtype=float), cells: int, step_stop: float, drop_all: int, state: wp.array(dtype=float),
    felt: Felt, edge: wp.array(dtype=float),
):
    """One thread: the felt's slip this tick in its own frame (mm), the total force, the leading side
    along its short axis (+1, -1, 0 when stopped or lifted) and the sides whose bow wave drops (the
    tick an edge stops leading; every side with ``drop_all``). The same per long-side bin of the
    edges (``edge``, EDGE rows of felt.ny) with that bin's own slip: as the wrist turns the felt, one
    end of an edge stops leading before the other and drops its pile first."""
    X = now[i_now]
    d = wp.transform_get_translation(X) - wp.transform_get_translation(before[i_before])
    R = wp.transform_get_rotation(X)
    local = wp.quat_rotate_inv(R, d) * 1000.0
    total = wp.float32(0.0)
    for i in range(cells):
        total = total + force[i]
    lead = wp.float32(0.0)
    if total > 0.05 and wp.abs(local[0]) > step_stop:
        lead = wp.sign(local[0])
    prev = state[3]
    state[0] = local[0]
    state[1] = local[1]
    state[2] = total
    state[3] = lead
    state[6] = wp.sqrt(local[0] * local[0] + local[1] * local[1])
    state[7] = state[7] + state[6]  # travel
    for s in range(2):
        side = float(2 * s - 1)
        drop = wp.float32(0.0)
        if (prev == side and lead != side) or drop_all != 0:
            drop = 1.0
        state[4 + s] = drop
    # A bin's slip along x: the felt point (0, y) now less where it was, in the felt's frame now.
    turn = wp.quat_inverse(R) * wp.transform_get_rotation(before[i_before])
    ny = felt.ny
    for b in range(ny):
        y = (float(b) + 0.5 - 0.5 * float(ny)) * felt.dy
        sx = local[0] - wp.quat_rotate(turn, wp.vec3(0.0, y, 0.0))[0] * 1000.0
        lead_b = wp.float32(0.0)
        if total > 0.05 and wp.abs(sx) > step_stop:
            lead_b = wp.sign(sx)
        prev_b = edge[b]
        edge[b] = lead_b
        edge[ny + b] = wp.abs(sx)
        for e in range(2):
            sgn = float(2 * e - 1)
            fall = wp.float32(0.0)
            if (prev_b == sgn and lead_b != sgn) or drop_all != 0:
                fall = 1.0
            edge[(2 + e) * ny + b] = fall


@wp.kernel
def wipe(
    now: wp.array(dtype=wp.transform), i_now: int, before: wp.array(dtype=wp.transform), i_before: int,
    grid: Grid, felt: Felt, prm: Wipe, half: int, seed: int,
    force: wp.array(dtype=float), load: wp.array(dtype=float), surf: wp.array(dtype=float),
    smap: wp.array2d(dtype=float),
    eta_cell: wp.array(dtype=float), eta_y: wp.array(dtype=float), mid_a: wp.array(dtype=float),
    mid_b: wp.array(dtype=float), fine_a: wp.array(dtype=float), fine_b: wp.array(dtype=float),
    dirt_a: wp.array(dtype=float), dirt_b: wp.array(dtype=float), dfine_a: wp.array(dtype=float),
    dfine_b: wp.array(dtype=float), phase_y: wp.array(dtype=float), coarse_a: wp.array(dtype=float),
    coarse_b: wp.array(dtype=float),
    spill_in: wp.array(dtype=float), pile_in: wp.array(dtype=float), release_in: wp.array(dtype=float),
    state: wp.array(dtype=float), bins: wp.array(dtype=float),
    C: wp.array2d(dtype=float), E: wp.array2d(dtype=float), h: wp.array2d(dtype=float), take: wp.array2d(dtype=float),
    load_acc: wp.array(dtype=float), smap_acc: wp.array2d(dtype=float), spill_out: wp.array(dtype=float),
    bow_acc: wp.array(dtype=float), dirty: wp.array(dtype=wp.int32),
):
    ty, tx = wp.tid()
    X = now[i_now]
    d = wp.transform_get_translation(X) - grid.origin
    col = int(wp.floor((wp.dot(d, grid.eu) - grid.u_min) / grid.res)) - half + tx
    row = int(wp.floor((grid.v_max - wp.dot(d, grid.ev)) / grid.res)) - half + ty
    if col < 0 or col >= grid.cols or row < 0 or row >= grid.rows:
        return
    u = grid.u_min + (float(col) + 0.5) * grid.res
    v = grid.v_max - (float(row) + 0.5) * grid.res
    P = grid.origin + u * grid.eu + v * grid.ev
    q = wp.transform_point(wp.transform_inverse(X), P)
    W = float(felt.nx) * felt.dx
    Lg = float(felt.ny) * felt.dy
    ax = wp.abs(q[0])
    ay = wp.abs(q[1])
    edge = wp.min(0.5 * W - ax, 0.5 * Lg - ay)  # < 0: outside the felt
    if edge < -0.001 * wp.max(4.4 * prm.pile_mm, prm.spill_mm):  # beyond the pile and spill rims
        return
    k = wp.clamp(int((q[1] + 0.5 * Lg) / felt.table_step), 0, felt.table_n - 1)
    b = wp.clamp(int((q[1] + 0.5 * Lg) / felt.dy), 0, felt.ny - 1)
    a = wp.clamp(int((q[0] + 0.5 * W) / felt.dx), 0, felt.nx - 1)
    qp = wp.transform_point(wp.transform_inverse(before[i_before]), P)  # this pixel in last tick's felt frame
    edge_prev = wp.min(0.5 * W - wp.abs(qp[0]), 0.5 * Lg - wp.abs(qp[1]))
    if ay <= 0.5 * Lg:
        # Behind a trailing edge: the loose chalk dragged off it, over the strip it uncovered in this tick, by
        # each pixel's uncovered share (a box a pixel wide at its own slip; centre tests drew a weave of lines).
        dn = (ax - 0.5 * W) / grid.res  # pixels outside the edge's line, now and a tick ago
        dp = (wp.abs(qp[0]) - 0.5 * W) / grid.res
        share = wp.clamp(dn + 0.5, 0.0, 1.0) - wp.clamp(dp + 0.5, 0.0, 1.0)
        if share > 0.0 and dn - dp > 1.0e-4:
            rs = 0
            if q[0] > 0.0:
                rs = 1
            ry = wp.clamp((q[1] + 0.5 * Lg) / felt.dy - 0.5, 0.0, float(felt.ny - 1))
            r0 = int(ry)
            r1 = wp.min(r0 + 1, felt.ny - 1)
            off = wp.lerp(release_in[rs * felt.ny + r0], release_in[rs * felt.ny + r1], ry - float(r0))
            if off > 0.0:
                strip = (dn - dp) * grid.res * 1000.0  # mm this pixel's edge moved
                C[row, col] = C[row, col] + off * take[row, col] * share / (felt.dy * 1000.0 * strip)
                dirty[0] = 1
    if edge < 0.0:
        if ax > 0.5 * W and ay <= 0.5 * Lg:
            # Ahead of (or behind) a long edge: the bow wave it laid down last tick (an end pile), linear between
            # the bins, thinning toward the corners, in clumps: a soft ridge (45%) over a wandering width and a
            # wedge (55%) out to twice that, both rising from the edge, the start ragged ahead of it.
            side = 0
            if q[0] > 0.0:
                side = 1
            fy = wp.clamp((q[1] + 0.5 * Lg) / felt.dy - 0.5, 0.0, float(felt.ny - 1))
            b0 = int(fy)
            b1 = wp.min(b0 + 1, felt.ny - 1)
            amount = wp.lerp(pile_in[side * felt.ny + b0], pile_in[side * felt.ny + b1], fy - float(b0))
            um = u * 1000.0
            vm = v * 1000.0
            width = prm.pile_mm
            tp = wp.float32(2.0)
            if amount > 0.0:
                yn = 2.0 * q[1] / Lg
                width = prm.pile_mm * (0.45 + 1.1 * patches(seed + 7, um, vm, 7.0)) * (0.6 + 0.6 * (1.0 - yn * yn))
                jag = 0.4 * prm.pile_mm * patches(seed + 14, um, vm, 9.0)  # mm ahead of the edge it starts
                tp = ((ax - 0.5 * W) * 1000.0 - jag) / width
            if amount > 0.0 and tp >= 0.0 and tp < 2.0:
                shape = 0.55 * wp.min(2.0 * tp, (2.0 - tp) / 1.5)  # from 0 at the edge: no hard line there
                if tp < 1.0:
                    shape = shape + 0.45 * (1.0 - wp.cos(6.2831853 * tp))
                taper = smoothstep(0.0, prm.taper_mm * 0.001, 0.5 * Lg - ay)
                lumps = 1.0 + prm.clumps * (1.8 * smoothstep(0.35, 0.65, patches(seed + 13, um, vm, prm.clump_mm)) - 0.9)
                clump = (0.6 + 0.8 * h[row, col]) * (0.7 + 0.6 * patches(seed + 9, um, vm, 5.0)) * lumps
                C[row, col] = C[row, col] + amount * shape * taper * clump / (felt.dy * 1000.0 * width)
                dirty[0] = 1
        if ay > 0.5 * Lg and ax <= 0.5 * W:
            # Past an end of the felt: last tick's spill of that end's cells, a haze falling off over spill_mm in
            # short dashes on the tooth's peaks, missing over half the line (a smooth ridge drew bright "cigars").
            ts = (ay - 0.5 * Lg) * 1000.0 / prm.spill_mm
            end = 0
            if q[1] > 0.0:
                end = 1
            fx = wp.clamp((q[0] + 0.5 * W) / felt.dx - 0.5, 0.0, float(felt.nx - 1))
            a0 = int(fx)
            spilled = wp.lerp(spill_in[end * felt.nx + a0], spill_in[end * felt.nx + wp.min(a0 + 1, felt.nx - 1)],
                              fx - float(a0))
            if spilled > 0.0 and ts < 1.0:
                dash = smoothstep(0.35, 0.75, patches(seed + 11, u * 1000.0 / 3.0, v * 1000.0, 2.0))
                gaps = smoothstep(0.4, 0.6, patches(seed + 12, u * 1000.0, v * 1000.0, 12.0))
                catch = (0.25 + 1.5 * dash * smoothstep(0.3, 0.8, h[row, col])) * (0.3 + 1.4 * gaps)
                fall = 2.5 * wp.exp(-2.5 * ts) / 0.917915  # integrates to 1 over the rim
                C[row, col] = C[row, col] + spilled * fall * catch / (felt.dx * 1000.0 * prm.spill_mm)
                dirty[0] = 1
        if edge_prev < 0.0:
            return
    # Under the felt for some of this tick: the rim's pressure ramp averaged over the pixel's path
    # through the felt (a pixel sampled once per tick would alias into lines across the motion).
    p = felt_pressure(force, felt, q[0], q[1]) * ramp_avg(prm.edge_mm * 0.001, edge_prev, edge)
    if p <= 0.0:
        return
    # Where this felt point was one tick ago: its slip along the board.
    moved = P - wp.transform_point(before[i_before], q)
    du = wp.dot(moved, grid.eu)
    dv = wp.dot(moved, grid.ev)
    ds = wp.sqrt(du * du + dv * dv) * 1000.0
    cell = a * felt.ny + b
    l_load = cell_value(load, felt, q[0], q[1])
    full = wp.clamp((cell_value(surf, felt, q[0], q[1]) + l_load) / prm.l_max, 0.0, 1.0)
    # The felt's patterns change as it travels, each line on its own phase: fibre lines and dirty
    # fibres come and go over morph_fine; the 3 mm lines, the strips' dirt and the wide streaks
    # over morph_mm. Only worn grooves (eta_y) stay.
    travel = state[7]
    tf = travel / prm.morph_fine + phase_y[k]
    cf = wp.cos(tf)
    sf = wp.sin(tf)
    tw = travel / prm.morph_mm + 0.5 * phase_y[k]
    cw = wp.cos(tw)
    sw = wp.sin(tw)
    wide = wp.max(1.0 + prm.coarse * (coarse_a[k] * cw + coarse_b[k] * sw), 0.2)
    eta = wp.max(eta_y[k] + mid_a[k] * cw + mid_b[k] * sw + fine_a[k] * cf + fine_b[k] * sf, 0.2)
    rub = wp.max(p - prm.p0, 0.0) * ds * eta_cell[cell] * eta * wide
    w = wp.min(p / prm.p_ref, 2.0)
    dirt = wp.clamp(1.0 + dirt_a[k] * sw - dirt_b[k] * cw + dfine_a[k] * cf + dfine_b[k] * sf, 0.3, 2.0)
    tex = (0.7 + 0.6 * h[row, col]) * dirt * take[row, col]
    c = C[row, col]
    # The felt grips chalk on the tooth's peaks better than in its pores: a stroke's rim (chalk
    # on peaks only) goes first, so an erased letter fades from its edges, not to an outline.
    pick = c * (1.0 - wp.exp(-prm.k_r * rub * (1.0 + prm.peaks * (h[row, col] - 0.5)))) * (1.0 - full)
    # The loose chalk on this felt point goes back along its own track (a trail behind each stroke),
    # more where the trailing edge's fibres spring free.
    back = wp.float32(1.0)
    lead = state[3]
    if lead != 0.0:
        back = 1.0 + prm.trail * (1.0 - smoothstep(0.0, prm.trail_mm * 0.001, 0.5 * W + lead * 0.5 * (q[0] + qp[0])))
    # The felt map met along the pixel's path this tick (one sample a tick aliased into a weave of lines).
    n_path = wp.clamp(int(ds / (felt.fres * 1000.0)) + 1, 1, 8)
    s_path = wp.float32(0.0)
    for j_path in range(n_path):
        t_path = (float(j_path) + 0.5) / float(n_path)
        s_path = s_path + felt_map(smap, felt, wp.lerp(qp[0], q[0], t_path), wp.lerp(qp[1], q[1], t_path))
    lay_s = s_path / float(n_path) * (1.0 - wp.exp(-ds / prm.lam_s)) * w * tex * back
    lay_l = prm.k_s * (l_load / prm.l_max) * w * ds * tex
    # The end strips push up to psi of what they pick up and smear past the felt's ends (ramping from 0 a cell
    # in: a step drew a line), and the end faces shed worked-in chalk there (rim times that share per mm).
    out = wp.float32(0.0)
    rim = wp.float32(0.0)
    if b == 0 or b == felt.ny - 1:
        out = prm.psi * (1.0 - smoothstep(0.0, felt.dy, 0.5 * Lg - ay))
        rim = prm.rim * out * (l_load / prm.l_max) * w * ds
    lay = (lay_s + lay_l) * (1.0 - out)
    embed = prm.eps * lay * w
    C[row, col] = c - pick + lay - embed
    E[row, col] = E[row, col] * (1.0 - wp.min(prm.k_e * rub, 1.0)) + embed
    dirty[0] = 1
    area = grid.res * grid.res * 1.0e6  # mm^2
    spill = out * (pick + lay_s + lay_l) + rim
    if b == 0:
        wp.atomic_add(spill_out, a, (1.0 - prm.spill_dust) * spill * area)
    if b == felt.ny - 1:
        wp.atomic_add(spill_out, felt.nx + a, (1.0 - prm.spill_dust) * spill * area)
    # The bow wave by this bin's own leading side (bins), so a turning felt drops it bin by bin.
    pushed = wp.float32(0.0)
    lead_b = bins[b]
    if lead_b > 0.0 and a == felt.nx - 1:
        pushed = prm.bow * pick
        wp.atomic_add(bow_acc, felt.ny + b, pushed * area)
    if lead_b < 0.0 and a == 0:
        pushed = prm.bow * pick
        wp.atomic_add(bow_acc, b, pushed * area)
    # Into the felt map bilinearly (to the nearest pixel, the turned board grid left a weave of lines).
    mx = wp.clamp((q[0] + 0.5 * W) / felt.fres - 0.5, 0.0, float(felt.fnx - 1))
    my = wp.clamp((q[1] + 0.5 * Lg) / felt.fres - 0.5, 0.0, float(felt.fny - 1))
    m0 = int(mx)
    n0 = int(my)
    m1 = wp.min(m0 + 1, felt.fnx - 1)
    n1 = wp.min(n0 + 1, felt.fny - 1)
    sx = mx - float(m0)
    sy = my - float(n0)
    scale = area / (felt.fres * felt.fres * 1.0e6)  # board pixel to felt-map pixel
    gain = ((1.0 - prm.phi - out) * pick - pushed - lay_s) * scale
    wp.atomic_add(smap_acc, n0, m0, gain * (1.0 - sx) * (1.0 - sy))
    wp.atomic_add(smap_acc, n0, m1, gain * sx * (1.0 - sy))
    wp.atomic_add(smap_acc, n1, m0, gain * (1.0 - sx) * sy)
    wp.atomic_add(smap_acc, n1, m1, gain * sx * sy)
    wp.atomic_add(load_acc, cell, -(lay_l + rim) * area)


@wp.kernel
def settle_map(
    prm: Wipe, felt: Felt, state: wp.array(dtype=float), smap: wp.array2d(dtype=float),
    smap_acc: wp.array2d(dtype=float), smap_new: wp.array2d(dtype=float), sink: wp.array(dtype=float),
    surf_new: wp.array(dtype=float), release: wp.array(dtype=float),
):
    """Per felt-map pixel: take this tick's changes, sink lam_m's share into the felt and shed what
    is above s_shed as dust (a loaded felt over a full board throws dust, sparse strokes hardly);
    the rest lags behind the felt's slip by ``drift`` of it (the board drags it toward the
    trailing edge), splatted bilinearly into smap_new, or, dragged past the edge, leaves the felt
    (release, per side and long-side bin); sums per cell."""
    j, i = wp.tid()
    s = wp.max(smap[j, i] + smap_acc[j, i], 0.0)
    smap_acc[j, i] = 0.0
    gone = s * (1.0 - wp.exp(-state[6] / prm.lam_m))
    shed = wp.max(s - gone - prm.s_shed, 0.0) * (1.0 - wp.exp(-state[6] / prm.lam_shed))
    px = felt.fres * felt.fres * 1.0e6
    wp.atomic_add(sink, map_cell(felt, j, i), gone * px)
    rest = s - gone - shed
    if rest <= 0.0:
        return
    if state[6] < 0.01:  # at rest: stays put
        wp.atomic_add(smap_new, j, i, rest)
        wp.atomic_add(surf_new, map_cell(felt, j, i), rest * px)
        return
    x = float(i) - prm.drift * state[0] / (felt.fres * 1000.0)
    y = wp.clamp(float(j) - prm.drift * state[1] / (felt.fres * 1000.0), 0.0, float(felt.fny - 1))
    if x < 0.0 or x > float(felt.fnx - 1):
        # Dragged past a long edge: off the felt, wiped on to the strip of board that edge just
        # uncovered (the next tick's wipe lays release_in there, evenly over the slip).
        side = 0
        if x > 0.0:
            side = 1
        b = wp.clamp(int(y * felt.fres / felt.dy), 0, felt.ny - 1)
        wp.atomic_add(release, side * felt.ny + b, rest * (1.0 - prm.release_dust) * px)  # the rest falls as dust
        return
    i0 = int(x)
    j0 = int(y)
    tx = x - float(i0)
    ty = y - float(j0)
    for n in range(4):
        ii = wp.min(i0 + n % 2, felt.fnx - 1)
        jj = wp.min(j0 + n // 2, felt.fny - 1)
        wx = 1.0 - tx
        if n % 2 == 1:
            wx = tx
        wy = 1.0 - ty
        if n // 2 == 1:
            wy = ty
        wgt = wx * wy
        if wgt > 0.0:
            wp.atomic_add(smap_new, jj, ii, rest * wgt)
            wp.atomic_add(surf_new, map_cell(felt, jj, ii), rest * wgt * px)


@wp.kernel
def settle(
    prm: Wipe, load: wp.array(dtype=float), surf: wp.array(dtype=float), stain: wp.array(dtype=float),
    sink: wp.array(dtype=float), surf_new: wp.array(dtype=float), load_acc: wp.array(dtype=float),
    spill_out: wp.array(dtype=float), spill_in: wp.array(dtype=float), nspill: int,
):
    """Per cell: the loose chalk's new total, its sinking share into the surface stain W and the
    load L, the spill handed on."""
    i = wp.tid()
    surf[i] = surf_new[i]
    load[i] = wp.clamp(load[i] + load_acc[i] + (1.0 - prm.stain) * sink[i], 0.0, prm.l_max)
    stain[i] = stain[i] + prm.stain * sink[i]
    surf_new[i] = 0.0
    sink[i] = 0.0
    load_acc[i] = 0.0
    if i < nspill:
        spill_in[i] = spill_out[i]
        spill_out[i] = 0.0


@wp.kernel
def piles(
    prm: Wipe, felt: Felt, bins: wp.array(dtype=float), step_settle: float, bow: wp.array(dtype=float),
    bow_acc: wp.array(dtype=float), smap: wp.array2d(dtype=float), surf: wp.array(dtype=float),
    pile_in: wp.array(dtype=float), release: wp.array(dtype=float), release_in: wp.array(dtype=float),
):
    """Per side and long-side bin: the bow wave grows; while the bin leads slower than v_settle
    (step_settle mm per tick) part of it settles ahead of the edge, so the pile takes the shape of
    the deceleration; a bin that stopped leading drops the rest with ``shed`` of its strip's
    loose chalk. Each bin by its own slip (``bins``, motion): a turning felt lays its pile along
    the arc its edge stops on. All into pile_in, laid by the next tick's wipe, as is release_in
    (loose chalk dragged off that edge)."""
    i = wp.tid()
    side = i // felt.ny
    b = i - side * felt.ny
    release_in[i] = release[i]
    release[i] = 0.0
    wave = bow[i] + bow_acc[i]
    bow_acc[i] = 0.0
    out = wp.float32(0.0)
    if bins[b] == float(2 * side - 1):
        out = wave * prm.settle * (1.0 - smoothstep(0.0, step_settle, bins[felt.ny + b]))
        wave = wave - out
    if bins[(2 + side) * felt.ny + b] > 0.0:
        a = 0
        if side == 1:
            a = felt.nx - 1
        i0 = int(float(a) * felt.dx / felt.fres)
        i1 = wp.min(int(float(a + 1) * felt.dx / felt.fres), felt.fnx)
        j0 = int(float(b) * felt.dy / felt.fres)
        j1 = wp.min(int(float(b + 1) * felt.dy / felt.fres), felt.fny)
        shed = wp.float32(0.0)
        for j in range(j0, j1):
            for k in range(i0, i1):
                drop = prm.shed * smap[j, k]
                smap[j, k] = smap[j, k] - drop
                shed = shed + drop
        shed = shed * felt.fres * felt.fres * 1.0e6
        cell = a * felt.ny + b
        surf[cell] = surf[cell] - shed
        out = out + wave + shed
        wave = 0.0
    bow[i] = wave
    pile_in[i] = out

@wp.kernel
def tooth(h: wp.array2d(dtype=float), take: wp.array2d(dtype=float), seed: int, res_mm: float, u0_mm: float,
          top_mm: float, cloud: float, cloud_mm: float):
    """Tooth height in [0, 1]: grain (pixel and 0.35 mm), millimetre clumps and board-scale wear;
    take: the wear patches' share of laid-back chalk, 1 + cloud (2 patches - 1). The noise lives
    in face millimetres (x = u, y = -v)."""
    r, c = wp.tid()
    x = u0_mm + (float(c) + 0.5) * res_mm
    y = top_mm + (float(r) + 0.5) * res_mm
    pixel = wp.randf(wp.rand_init(seed, r * 7919 + c))
    grain = 0.5 * pixel + 0.5 * value_noise(seed + 4, x / 0.35, y / 0.35)
    clump = value_noise(seed + 1, x / 0.9, y / 0.9)
    low = value_noise(seed + 2, x / 4.0, y / 4.0)
    wear = value_noise(seed + 3, x / 60.0, y / 60.0)
    h[r, c] = wp.clamp(0.45 * grain + 0.30 * clump + 0.15 * low + 0.10 * wear, 0.0, 1.0)
    take[r, c] = wp.max(1.0 + cloud * (2.0 * patches(seed + 5, x, y, cloud_mm) - 1.0), 0.1)


@wp.kernel
def stamp(
    points: wp.array(dtype=wp.vec4), dirs: wp.array(dtype=wp.vec2), tips: wp.array(dtype=wp.vec4), grid: Grid,
    half: int, reach_n: float, reach_max: float, depth_sat: float, a_w: float, streak: wp.array(dtype=float),
    streak_step: float, h: wp.array2d(dtype=float), T: wp.array2d(dtype=float),
):
    """One chalk tip contact (u, v, force N, streak phase m) per point, the tip's worn face an
    ellipse (semi-axes m, cos and sin of its major axis on the face): the tooth it reaches. Even
    a hard press leaves the deepest pores (h < 1 - reach_max) bare; the chalk grows over depth_sat
    of the tooth above the reach, so the core has grain and holes."""
    k, ty, tx = wp.tid()
    s = points[k]
    col = int(wp.floor((s[0] - grid.u_min) / grid.res)) - half + tx
    row = int(wp.floor((grid.v_max - s[1]) / grid.res)) - half + ty
    if col < 0 or col >= grid.cols or row < 0 or row >= grid.rows:
        return
    du = grid.u_min + (float(col) + 0.5) * grid.res - s[0]
    dv = grid.v_max - (float(row) + 0.5) * grid.res - s[1]
    e = tips[k]
    x = (du * e[2] + dv * e[3]) / e[0]
    y = (-du * e[3] + dv * e[2]) / e[1]
    r2 = x * x + y * y
    if r2 >= 1.0:
        return
    t = dirs[k]
    across = -du * t[1] + dv * t[0] + s[3]  # offset across the stroke: the tip's own ridges
    n = streak.shape[0]
    j = int(wp.floor(across / streak_step)) % n
    if j < 0:
        j = j + n
    p = s[2] * wp.sqrt(1.0 - r2) * streak[j]
    reach = reach_max * wp.pow(wp.clamp(p / reach_n, 0.0, 1.0), 0.7)
    depth = h[row, col] - (1.0 - reach)
    if depth <= 0.0:
        return
    wp.atomic_max(T, row, col, a_w * wp.min(depth / depth_sat, 1.0))


@wp.kernel
def lay_chalk(
    T: wp.array2d(dtype=float), C: wp.array2d(dtype=float), E: wp.array2d(dtype=float),
    row0: int, col0: int, eps_w: float, c_sat: float,
):
    i, j = wp.tid()
    r = row0 + i
    c = col0 + j
    if r < 0 or c < 0 or r >= T.shape[0] or c >= T.shape[1]:
        return
    t = T[r, c]
    if t <= 0.0:
        return
    T[r, c] = 0.0
    add = t * wp.max(1.0 - C[r, c] / c_sat, 0.0)
    C[r, c] = C[r, c] + add * (1.0 - eps_w)
    E[r, c] = E[r, c] + add * eps_w


class ChalkField(FieldBase):
    """The chalk on the board and the felt's own state (one eraser) on the GPU (field.FieldBase)."""

    PARAMS, Params, TEXTURE = PARAMS, Wipe, TEXTURE
    TABLES = ("eta_cell", "eta_y", "mid_a", "mid_b", "fine_a", "fine_b", "dirt_a", "dirt_b", "dfine_a", "dfine_b",
              "phase_y", "coarse_a", "coarse_b")
    TRANSIENT = ("load_acc", "smap_acc", "smap_new", "sink", "surf_new", "spill_in", "spill_out", "bow", "bow_acc",
                 "pile_in", "release", "release_in", "state", "bins", "force", "force_prev")
    WIPED = "wipe_area"  # the means' key sim.report traces
    TAKES_UP = False  # a loaded chalk felt sheds more dust than it picks up off a sparse board
    dry_every = 0

    def __init__(self, grid, frame, felt, params=None, device="cuda:0", dt=1 / 240):
        super().__init__(grid, frame, felt, params, device)
        f, p, zeros = self.felt, self.prm, self.zeros
        self.C, self.E, self.h, self.T = (zeros(*self.shape) for _ in range(4))
        self.take = wp.full(self.shape, 1.0, dtype=float, device=device)
        self.step_stop = p.v_stop * dt * 1000.0  # mm per tick
        self.step_settle = p.v_settle * dt * 1000.0
        self.load, self.surf, self.stain, self.sink, self.surf_new, self.load_acc = (zeros(self.cells) for _ in range(6))
        self.smap, self.smap_acc, self.smap_new = (zeros(f.fny, f.fnx) for _ in range(3))
        self.spill_in, self.spill_out = zeros(2 * f.nx), zeros(2 * f.nx)
        self.bow, self.bow_acc, self.pile_in, self.release, self.release_in = (zeros(2 * f.ny) for _ in range(5))
        self.state, self.bins = zeros(MOTION), zeros(EDGE * f.ny)
        rng = np.random.default_rng(self.seed)
        self._set_tables(self.tables(rng, TEXTURE))
        # The chalk tip's ridges across a stroke, 0.25 mm apart: fine and weak. A ridge runs
        # the stroke's whole length at its offset: a 0.75 mm, +-35% pattern left some strokes'
        # middles dim from end to end (double lines, hollow once erased).
        self.streak = wp.array(np.clip(1 + 0.08 * smooth_noise(rng, 64, 1.5, 1), 0.85, 1.15), dtype=float, device=device)

    def rim_mm(self):
        """The spill and pile rims past the felt."""
        return max(self.prm.spill_mm, 4.4 * self.prm.pile_mm)

    def tables(self, rng, tx):
        """Per-cell efficiency and the long-side tables of one felt: worn grooves (eta_y, they stay),
        and two patterns (a, b) each of the 3 mm efficiency noise, the fibre lines, the strips' 8 mm
        dirt, their dirty fibres and the wide streaks: the kernel turns between a and b as the felt
        travels, by phase_y (smooth along the felt), so lines come and go."""
        n, mm = self.felt.table_n, 1e-3 / self.felt.table_step  # table samples per mm
        eta_cell = np.clip(1 + tx["cell"] * rng.standard_normal(self.cells), 0.8, 1.2)
        eta_y = grooves(rng, n, mm, tx["grooves"], tx["groove_depth"])
        mid, dirt = pair(rng, n, mm, tx["mid"], 3), pair(rng, n, mm, tx["dirt"], 8)
        coarse = pair(rng, n, mm, tx["coarse"], 22, 1)
        return dict(eta_cell=eta_cell, eta_y=eta_y, mid_a=mid[0], mid_b=mid[1], fine_a=tx["fine"] * fibres(rng, n, mm),
                    fine_b=tx["fine"] * fibres(rng, n, mm), dirt_a=dirt[0], dirt_b=dirt[1],
                    dfine_a=tx["dirt_fine"] * fibres(rng, n, mm), dfine_b=tx["dirt_fine"] * fibres(rng, n, mm),
                    phase_y=2.5 * smooth_noise(rng, n, 5 * mm), coarse_a=coarse[0], coarse_b=coarse[1])

    # ------------------------------------------------------------------ board
    def make_tooth(self):
        g = self.grid
        wp.launch(tooth, dim=self.shape, device=self.device, inputs=[
            self.h, self.take, int(self.seed), g.res * 1000.0, g.u_min * 1000.0, -g.v_max * 1000.0, self.prm.cloud,
            self.prm.cloud_mm])

    def write(self, strokes):
        """Chalk strokes: each a dict(points (n, 2) face u, v in m, force (n,) N, optional tip (n, 3):
        the worn tip's semi-axes (m) and the angle of its major axis on the face (a round tip of
        WRITE width without), optional embed: the share pressed into the pores); one stroke's stamps
        take the per-pixel maximum, strokes add."""
        g, width = self.grid, WRITE["width"]
        rng = np.random.default_rng(len(strokes))
        for stroke in strokes:
            pts = np.asarray(stroke["points"], float)
            if len(pts) < 2:
                continue
            phase0 = rng.uniform(0, 0.016)
            tip = stroke.get("tip")
            tip = np.tile([width / 2, width / 2, 0.0], (len(pts), 1)) if tip is None else np.asarray(tip, float)
            half = int(np.ceil(tip[:, :2].max() / g.res)) + 1
            s, t, uv, tangent = self._resample(pts)
            n = len(t)
            force = np.interp(t, s, np.asarray(stroke["force"], float))
            a, b, angle = (np.interp(t, s, tip[:, k]) for k in range(3))
            points = wp.array(np.c_[uv, force, np.full(n, phase0)].astype(np.float32), dtype=wp.vec4, device=self.device)
            dirs = wp.array(tangent.astype(np.float32), dtype=wp.vec2, device=self.device)
            tips = wp.array(np.c_[a, b, np.cos(angle), np.sin(angle)].astype(np.float32), dtype=wp.vec4, device=self.device)
            wp.launch(stamp, dim=(n, 2 * half + 1, 2 * half + 1), device=self.device, inputs=[
                points, dirs, tips, g, half, WRITE["reach_n"], WRITE["reach_max"], WRITE["depth_sat"], WRITE["a_w"],
                self.streak, 0.00025, self.h, self.T])
            lo, hi = self._reach(uv, half)
            wp.launch(lay_chalk, dim=(int(hi[0] - lo[0] + 1), int(hi[1] - lo[1] + 1)), device=self.device, inputs=[
                self.T, self.C, self.E, int(lo[0]), int(lo[1]), float(stroke.get("embed", WRITE["eps_w"])), WRITE["c_sat"]])

    # ------------------------------------------------------------------ wiping
    def wipe_tick(self, now, i_now, before, i_before, drop_all=0):
        """One wiping step with the cell forces in ``self.force`` (N) and the eraser at ``now[i_now]``,
        previously at ``before[i_before]`` (wp.transform arrays)."""
        f = self.felt
        wp.launch(motion, dim=1, device=self.device, inputs=[
            now, i_now, before, i_before, self.force, self.cells, self.step_stop, int(drop_all), self.state, f,
            self.bins])
        wp.launch(wipe, dim=(2 * self.half + 1, 2 * self.half + 1), device=self.device, inputs=[
            now, i_now, before, i_before, self.grid, f, self.prm, self.half, int(self.seed),
            self.force, self.load, self.surf, self.smap, *(getattr(self, key) for key in self.TABLES), self.spill_in,
            self.pile_in, self.release_in, self.state, self.bins, self.C, self.E,
            self.h, self.take, self.load_acc, self.smap_acc, self.spill_out, self.bow_acc, self.dirty])
        wp.launch(settle_map, dim=(f.fny, f.fnx), device=self.device, inputs=[
            self.prm, f, self.state, self.smap, self.smap_acc, self.smap_new, self.sink, self.surf_new, self.release])
        wp.copy(self.smap, self.smap_new)
        self.smap_new.zero_()
        wp.launch(settle, dim=self.cells, device=self.device, inputs=[
            self.prm, self.load, self.surf, self.stain, self.sink, self.surf_new, self.load_acc, self.spill_out,
            self.spill_in, 2 * f.nx])
        wp.launch(piles, dim=2 * f.ny, device=self.device, inputs=[
            self.prm, f, self.bins, self.step_settle, self.bow, self.bow_acc, self.smap, self.surf, self.pile_in,
            self.release, self.release_in])

    # ------------------------------------------------------------------ host access
    def set_state(self, C=None, E=None, h=None, load=None, surf=None, stain=None):
        """Host arrays; ``surf`` (cells,) C mm^2 is spread evenly over each cell's map pixels."""
        for array, value in ((self.C, C), (self.E, E), (self.h, h), (self.load, load), (self.stain, stain)):
            if value is not None:
                array.assign(np.asarray(value, np.float32))
        if surf is not None:
            f = self.felt
            surf = np.asarray(surf, np.float32)
            self.surf.assign(surf)
            a = np.clip(((np.arange(f.fnx) + 0.5) * f.fres / f.dx).astype(int), 0, f.nx - 1)
            b = np.clip(((np.arange(f.fny) + 0.5) * f.fres / f.dy).astype(int), 0, f.ny - 1)
            cell = a[None, :] * f.ny + b[:, None]
            count = np.bincount(cell.ravel(), minlength=self.cells)
            density = surf / np.maximum(count, 1) / (f.fres * f.fres * 1e6)
            self.smap.assign(density[cell].astype(np.float32))

    def material(self):
        """(chalk the felt holds, chalk in the window), C mm^2 and summed C + E."""
        felt = self.load.numpy().sum() + self.surf.numpy().sum() + self.stain.numpy().sum()
        return float(felt), float(self.C.numpy().sum() + self.E.numpy().sum())

    def means(self, L):
        """The board's means as ALE-R's run comparisons took them: coverage 1 - exp(-(C + E)) over the window
        and the wipe area."""
        cover = 1.0 - np.exp(-(self.C.numpy() + self.E.numpy()))
        return dict(coverage=float(cover.mean()), wipe_area=float(cover[L.area(L.WIPE_AREA)].mean()))


KAPPA = 1.0  # coverage alpha = 1 - exp(-kappa (C + E))
# Felt whitening, per cell: beta = beta_max (1 - exp(-chalk / l_s)) (C mm^2).
FELT_WHITE = dict(l_s=120.0, beta_max=0.75)
