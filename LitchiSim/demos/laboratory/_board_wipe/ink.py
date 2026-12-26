"""Dry-erase ink on the board as fields driven by the felt's measured cell forces.

Ink is RGB optical density (natural log: a film's reflectance is the board's times exp(-OD)), so any mix
of the three inks stays exact in three channels. Board (row 0 at the top): F the film, S its wet share,
H loose ink (debris, haze), M gloss lost to the release agent and the rub; static: G ghosts (bonded to the
coating), b scratch depth, a the film's bond factor. Felt (its own frame): Sd dry flakes and Sw wet ink
on the fibre tips, L ink worked into each cell, a debris band per long edge bin. Per pixel under the felt
each tick, with p the cell pressure (times the worn rim's ramp and the felt's texture),
tau = mu p (1 - rho_b b), w = min(p / p_ref, 2), ds the slip (mm) and capt = 1 - (mean(L) / l_max)^3:

    dry film   dF = F (1 - S) (1 - exp(-ds/l_d clip(tau / (tau_f a) - 1, 0, 3)))
    haze       dH = H (1 - exp(-ds/l_h clip(tau / tau_h - 1, 0, 3)))
    wet ink    dW = F S c_w (1 - exp(-w ds / l_w))                        -> Sw
    loose = dF + dH:  capt (1 - beta_lead - phi) -> Sd,  capt beta (front 10 mm) -> band,  capt phi -> tray,
                      (1 - capt) stays as H
    lay back   H += Sd (1 - exp(-ds/lam_d)) min(w, 1) + (k_s l_h / 3) (L / l_max) dirt(y) streak(y) r_h
               F += Sw (1 - exp(-ds/lam_w)) min(w, 1) (0.6 + 0.4 min(dirt streak, 2.5))   (wet)
    gloss      M += kappa_o mean(dF) + kappa_r w ds

streak(y) is the fibre bundles' uneven uptake (haze in streaks along the stroke). The tips' ink sinks into
L over lam_m / lam_mw mm of slip. A bin that stops leading drops its band: ``fall`` into the tray, the rest
ahead of the edge in clumps and specks. physics.WipePhysics feeds it the felt cell forces each tick and
applies the felt's friction.
"""

import math

import numpy as np
import warp as wp

from .field import (Felt, FieldBase, Grid, cell_value, felt_map, fibres, grooves, lattice, map_cell, pair, ramp_avg,
                    smooth_noise, smoothstep, value_noise)

MOTION = 2  # motion state: the felt's slip this tick and its travel (mm)
EDGE = 3  # per long-side bin: leading side, drop -x, drop +x (the felt turns: bins differ)
SPECK_MEAN = 0.05152  # mean of speck(): 1 - (1 - 0.04) (1 - 0.012)


@wp.struct
class Ink:
    mu: float  # felt on the board (the device's friction too)
    tau_f: float  # kPa, median shear strength of a dry film's bond
    tau_h: float  # kPa, of loose ink
    l_d: float  # mm of slip over which an overstressed film detaches
    l_h: float
    c_w: float  # share of the wet ink a pass of the fibre tips can wick
    l_w: float
    w0: float  # OD of a wet film the board's texture holds against the fibres
    beta: float  # share of the leading row's detached ink pushed ahead in the debris band
    phi: float  # share of the detached ink falling straight off (into the tray, out of the picture)
    lam_d: float  # mm of slip over which the tips lay their dry flakes back (haze trail)
    lam_w: float  # and their wet ink (the smear)
    k_s: float  # haze a full felt lays per mm of slip at p_ref
    lam_m: float  # mm of slip over which the tips' flakes sink into the felt
    lam_mw: float  # and their wet ink
    l_max: float  # OD mm^2 a cell holds
    p_ref: float  # kPa, the nominal press
    edge_mm: float  # pressure falls to 0 over this rim of the felt
    kappa_o: float
    kappa_r: float
    rho_b: float  # how much of a scratch the fibres cannot reach
    pile_mm: float  # the dropped debris band lies within this of the edge
    fall: float  # share of a dropped band falling into the tray
    morph_mm: float  # mm of travel over which the felt's 3 mm lines and dirt change
    morph_fine: float  # and its fibre lines


# Calibrated to the reference look (README, Calibration): a pass at 8 N leaves ~3% of a dry film and takes ~80%
# of loose haze; a felt at 0.13 of l_max lays ~3% of a stroke back.
PARAMS = dict(mu=0.35, tau_f=0.14, tau_h=0.03, l_d=1.5, l_h=90.0, c_w=0.5, l_w=5.0, w0=0.05, beta=0.25, phi=0.04,
              lam_d=300.0, lam_w=5.0, k_s=0.0277, lam_m=15.0, lam_mw=60.0, l_max=3000.0, p_ref=1.0, edge_mm=4.0,
              kappa_o=0.5, kappa_r=0.004, rho_b=0.8, pile_mm=8.0, fall=0.6, morph_mm=60.0, morph_fine=25.0)
# Felt texture along its long side: pressure noise at 3 mm and 0.3-1.5 mm (fibre lines), worn grooves, the dirt
# of its fibres; the uneven ink uptake of its fibre bundles (streak: lines every 2-4 mm over 10-30 mm loaded
# bands, mean 1); the long edges' wear, wandering and worn round (bow_mm more at the ends), the corners' rounding.
TEXTURE = dict(mid=0.08, fine=0.22, grooves=2, groove_depth=0.35, dirt=0.10, dirt_fine=0.08,
               line_mm=(0.6, 1.6), line_gap_mm=(2.0, 4.0), line_max=2.5, line_floor=0.15,
               bands=(2, 5), band_mm=(10.0, 30.0), band_gain=(0.3, 0.6), band_floor=1.0, wear_mm=5.0, wear_scale_mm=10.0,
               bow_mm=4.0, corner_mm=8.0)
# The board: the bond's spread (log-normal sigma), the share of an old film that bonds to the
# coating as it ages (more in scratches; in patches: patch x smoothstep(patch_lo, patch_hi) of noise
# at patch_mm, so a ghost is broken), the ghost's spread into the coating (Gaussian sigma, mm), the
# wet share's drying time (s), drying every N frames.
BOARD = dict(sigma_a=0.35, gamma=0.03, gamma_b=0.10, patch=2.0, patch_lo=0.42, patch_hi=0.72, patch_mm=9.0,
             ghost_blur_mm=0.9, tau_dry=8.0, dry_every=3)
# Writing: the coffee ring (edge excess, width m) of a marker film.
WRITE = dict(ring=0.35, ring_w=0.00035)


@wp.func
def speck(seed: int, x: float, y: float):
    """Board-fixed debris specks at face millimetres: 1 on a 0.5 mm cell (4% of them) or a 1.1 mm
    clump (1.2%), else 0; mean SPECK_MEAN."""
    s = wp.float32(0.0)
    if lattice(seed, int(wp.floor(x / 0.5)), int(wp.floor(y / 0.5))) < 0.04:
        s = 1.0
    if lattice(seed + 1, int(wp.floor(x / 1.1)), int(wp.floor(y / 1.1))) < 0.012:
        s = 1.0
    return s


@wp.func
def mean3(x: wp.vec3):
    return (x[0] + x[1] + x[2]) / 3.0


@wp.func
def splat(smap: wp.array2d(dtype=wp.vec3), felt: Felt, xl: float, yl: float, value: wp.vec3):
    """Add to a fibre-tip map bilinearly (to the nearest pixel, a board grid turned against the map's
    gave some map pixels two board pixels and others none: a weave laid back as lines)."""
    mx = wp.clamp((xl + 0.5 * float(felt.nx) * felt.dx) / felt.fres - 0.5, 0.0, float(felt.fnx - 1))
    my = wp.clamp((yl + 0.5 * float(felt.ny) * felt.dy) / felt.fres - 0.5, 0.0, float(felt.fny - 1))
    m0 = int(mx)
    n0 = int(my)
    m1 = wp.min(m0 + 1, felt.fnx - 1)
    n1 = wp.min(n0 + 1, felt.fny - 1)
    sx = mx - float(m0)
    sy = my - float(n0)
    wp.atomic_add(smap, n0, m0, value * ((1.0 - sx) * (1.0 - sy)))
    wp.atomic_add(smap, n0, m1, value * (sx * (1.0 - sy)))
    wp.atomic_add(smap, n1, m0, value * ((1.0 - sx) * sy))
    wp.atomic_add(smap, n1, m1, value * (sx * sy))


@wp.func
def rim(wear_lo: wp.array(dtype=float), wear_hi: wp.array(dtype=float), felt: Felt, x: float, y: float):
    """How far the worn long edge on x's side has receded at y (m; the rounded corners included)."""
    k = wp.clamp(int((y + 0.5 * float(felt.ny) * felt.dy) / felt.table_step), 0, felt.table_n - 1)
    if x > 0.0:
        return wear_hi[k]
    return wear_lo[k]


@wp.kernel
def motion(
    now: wp.array(dtype=wp.transform), i_now: int, before: wp.array(dtype=wp.transform), i_before: int,
    force: wp.array(dtype=float), cells: int, step_stop: float, drop_all: int, state: wp.array(dtype=float),
    felt: Felt, edge: wp.array(dtype=float),
):
    """One thread: the felt's slip this tick (mm) and its travel, and per long-side bin (``edge``, EDGE
    rows of felt.ny) its lead along the short axis (+1, -1, 0 when stopped or lifted) and the sides
    whose band drops (the tick it stops leading; every side with ``drop_all``): as the wrist turns the
    felt, one end of an edge stops leading before the other and drops its band first."""
    X = now[i_now]
    d = wp.transform_get_translation(X) - wp.transform_get_translation(before[i_before])
    R = wp.transform_get_rotation(X)
    local = wp.quat_rotate_inv(R, d) * 1000.0
    total = wp.float32(0.0)
    for i in range(cells):
        total = total + force[i]
    state[0] = wp.sqrt(local[0] * local[0] + local[1] * local[1])
    state[1] = state[1] + state[0]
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
        for e in range(2):
            sgn = float(2 * e - 1)
            fall = wp.float32(0.0)
            if (prev_b == sgn and lead_b != sgn) or drop_all != 0:
                fall = 1.0
            edge[(1 + e) * ny + b] = fall


@wp.kernel
def wipe(
    now: wp.array(dtype=wp.transform), i_now: int, before: wp.array(dtype=wp.transform), i_before: int,
    grid: Grid, felt: Felt, prm: Ink, half: int, seed: int,
    force: wp.array(dtype=float), load: wp.array(dtype=wp.vec3),
    sd_map: wp.array2d(dtype=wp.vec3), sw_map: wp.array2d(dtype=wp.vec3),
    eta_y: wp.array(dtype=float), mid_a: wp.array(dtype=float), mid_b: wp.array(dtype=float),
    fine_a: wp.array(dtype=float), fine_b: wp.array(dtype=float), phase_y: wp.array(dtype=float),
    dirt_a: wp.array(dtype=float), dirt_b: wp.array(dtype=float), dfine_a: wp.array(dtype=float),
    dfine_b: wp.array(dtype=float), streak: wp.array(dtype=float), wear_lo: wp.array(dtype=float),
    wear_hi: wp.array(dtype=float),
    pile_in: wp.array(dtype=wp.vec3), state: wp.array(dtype=float), bins: wp.array(dtype=float),
    F: wp.array2d(dtype=wp.vec3), S: wp.array2d(dtype=float), H: wp.array2d(dtype=wp.vec3),
    M: wp.array2d(dtype=float), b_tex: wp.array2d(dtype=float), a_tex: wp.array2d(dtype=float),
    load_acc: wp.array(dtype=wp.vec3), sd_acc: wp.array2d(dtype=wp.vec3), sw_acc: wp.array2d(dtype=wp.vec3),
    bow_acc: wp.array(dtype=wp.vec3), dirty: wp.array(dtype=wp.int32),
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
    # The long edges are worn (each receded by its own wear along y, the corners rounded): where a
    # stroke stops, the wiped patch ends raggedly, not along a straight edge.
    hx = 0.5 * W - rim(wear_lo, wear_hi, felt, q[0], q[1])
    edge = wp.min(hx - ax, 0.5 * Lg - ay)  # < 0: outside the felt
    if edge < -0.001 * prm.pile_mm:
        return
    qp = wp.transform_point(wp.transform_inverse(before[i_before]), P)  # this pixel in last tick's felt frame
    edge_prev = wp.min(0.5 * W - rim(wear_lo, wear_hi, felt, qp[0], qp[1]) - wp.abs(qp[0]), 0.5 * Lg - wp.abs(qp[1]))
    if edge < 0.0:
        if ax > hx and ay <= 0.5 * Lg:
            # Ahead of (or behind) a long edge: the debris band it dropped last tick (linear between
            # the bins), falling off over pile_mm, some as haze and most as board-fixed specks.
            side = 0
            if q[0] > 0.0:
                side = 1
            fy = wp.clamp((q[1] + 0.5 * Lg) / felt.dy - 0.5, 0.0, float(felt.ny - 1))
            b0 = int(fy)
            b1 = wp.min(b0 + 1, felt.ny - 1)
            amount = wp.lerp(pile_in[side * felt.ny + b0], pile_in[side * felt.ny + b1], fy - float(b0))
            # A third rolls up in board-fixed clumps 0.5-1.5 pile_mm out, a broken, wavering line; two
            # thirds are lone specks (at half the band the line read as one dark hair on camera).
            reach = prm.pile_mm * (0.5 + value_noise(seed + 8, u * 333.0, v * 333.0))
            t = (ax - hx) * 1000.0 / reach
            if mean3(amount) > 0.0 and t < 1.0:
                clump = smoothstep(0.3, 0.7, value_noise(seed + 7, u * 250.0, v * 250.0)) * 2.0
                spot = 0.35 * (0.4 + 1.2 * value_noise(seed + 5, u * 500.0, v * 500.0)) * clump
                spot = spot + 0.65 * speck(seed + 3, u * 1000.0, v * 1000.0) / SPECK_MEAN
                H[row, col] = H[row, col] + amount * (2.0 * (1.0 - t) * spot / (felt.dy * 1000.0 * reach))
                dirty[0] = 1
        if edge_prev < 0.0:
            return
    # Under the felt for some of this tick: the rim's pressure ramp averaged over the pixel's path
    # through the felt (a pixel sampled once per tick would alias into lines across the motion).
    p = cell_value(force, felt, q[0], q[1]) / (felt.dx * felt.dy) * 0.001
    p = p * ramp_avg(prm.edge_mm * 0.001, edge_prev, edge)
    if p <= 0.0:
        return
    moved = P - wp.transform_point(before[i_before], q)  # this felt point's slip along the board
    du = wp.dot(moved, grid.eu)
    dv = wp.dot(moved, grid.ev)
    ds = wp.sqrt(du * du + dv * dv) * 1000.0
    k = wp.clamp(int((q[1] + 0.5 * Lg) / felt.table_step), 0, felt.table_n - 1)
    b = wp.clamp(int((q[1] + 0.5 * Lg) / felt.dy), 0, felt.ny - 1)
    a = wp.clamp(int((q[0] + 0.5 * W) / felt.dx), 0, felt.nx - 1)
    # The felt's texture changes as it travels, each line on its own phase: fibre lines come and go
    # over morph_fine, the 3 mm lines and the fibres' dirt over morph_mm; worn grooves (eta_y) stay.
    travel = state[1]
    tf = travel / prm.morph_fine + phase_y[k]
    tw = travel / prm.morph_mm + 0.5 * phase_y[k]
    cf = wp.cos(tf)
    sf = wp.sin(tf)
    cw = wp.cos(tw)
    sw = wp.sin(tw)
    eta = wp.max(eta_y[k] + mid_a[k] * cw + mid_b[k] * sw + fine_a[k] * cf + fine_b[k] * sf, 0.2)
    pl = p * eta
    tau = prm.mu * pl * (1.0 - prm.rho_b * b_tex[row, col])
    w = wp.min(pl / prm.p_ref, 2.0)
    load_here = cell_value(load, felt, q[0], q[1])
    full = wp.clamp(mean3(load_here) / prm.l_max, 0.0, 1.0)
    capt = 1.0 - full * full * full
    f = F[row, col]
    s = S[row, col]
    h = H[row, col]
    r_d = 1.0 - wp.exp(-ds / prm.l_d * wp.clamp(tau / (prm.tau_f * a_tex[row, col]) - 1.0, 0.0, 3.0))
    r_h = 1.0 - wp.exp(-ds / prm.l_h * wp.clamp(tau / prm.tau_h - 1.0, 0.0, 3.0))
    r_w = prm.c_w * (1.0 - wp.exp(-w * ds / prm.l_w))
    d_dry = f * (r_d * (1.0 - s))
    # Capillarity: the fibres wick only the wet ink above a thin film the board's texture holds.
    d_wet = f * (r_w * s * wp.clamp(1.0 - prm.w0 / wp.max(mean3(f), 1.0e-6), 0.0, 1.0))
    d_haze = h * r_h
    # The tips' ink met along the pixel's path this tick (one sample a tick aliased into a weave of lines).
    n_path = wp.clamp(int(ds / (felt.fres * 1000.0)) + 1, 1, 8)
    sd = wp.vec3(0.0)
    swt = wp.vec3(0.0)
    for j in range(n_path):
        t_path = (float(j) + 0.5) / float(n_path)
        xl = wp.lerp(qp[0], q[0], t_path)
        yl = wp.lerp(qp[1], q[1], t_path)
        sd = sd + felt_map(sd_map, felt, xl, yl)
        swt = swt + felt_map(sw_map, felt, xl, yl)
    sd = sd / float(n_path)
    swt = swt / float(n_path)
    # The tips lay back by contact, which a press past the nominal does not widen, mostly from the loaded fibre
    # bundles (streak): haze and smear drag out in streaks, each running out of ink at its own length.
    dirt = wp.clamp(1.0 + dirt_a[k] * sw - dirt_b[k] * cw + dfine_a[k] * cf + dfine_b[k] * sf, 0.3, 2.0) * streak[k]
    contact = wp.min(w, 1.0)
    lay_d = sd * ((1.0 - wp.exp(-ds / prm.lam_d)) * contact)
    lay_w = swt * ((1.0 - wp.exp(-ds / prm.lam_w)) * contact * (0.6 + 0.4 * wp.min(dirt, 2.5)))
    # The loaded felt and the board's haze settle towards a balance at the haze's pick-up rate, so nothing is
    # laid where the rim's press is too light to pick any up.
    lay_l = load_here * (prm.k_s / prm.l_max * dirt * prm.l_h / 3.0 * r_h)
    # The front 10 mm (two rows) push flakes ahead: the worn, rounded rim alone pressed too lightly to
    # detach much, and its band dropped almost no specks.
    lead_b = bins[b]
    push = wp.float32(0.0)
    if (lead_b > 0.0 and a >= felt.nx - 2) or (lead_b < 0.0 and a <= 1):
        push = prm.beta
    # Flakes of a detached film may fall or ride ahead of the leading row; fine haze sticks to the
    # fibres. A loaded felt holds less: the rest stays on the board, pushed around.
    keep = (d_dry + d_haze) * (1.0 - capt)
    capture = (d_dry * (1.0 - push - prm.phi) + d_haze) * capt
    f_new = f - d_dry - d_wet + lay_w
    fm = mean3(f_new)
    wet = s * mean3(f) - mean3(d_wet) + mean3(lay_w)
    s_new = wp.float32(0.0)
    if fm > 1.0e-6:
        s_new = wp.clamp(wet / fm, 0.0, 1.0)
    F[row, col] = f_new
    S[row, col] = s_new
    H[row, col] = h - d_haze + keep + lay_d + lay_l
    M[row, col] = M[row, col] + prm.kappa_o * mean3(d_dry) + prm.kappa_r * w * ds
    dirty[0] = 1
    area = grid.res * grid.res * 1.0e6  # mm^2
    scale = area / (felt.fres * felt.fres * 1.0e6)  # board pixel to fibre-tip map pixel
    splat(sd_acc, felt, q[0], q[1], (capture - lay_d) * scale)
    splat(sw_acc, felt, q[0], q[1], (d_wet - lay_w) * scale)
    wp.atomic_add(load_acc, a * felt.ny + b, -lay_l * area)
    if push > 0.0:
        side = 0
        if lead_b > 0.0:
            side = 1
        wp.atomic_add(bow_acc, side * felt.ny + b, d_dry * (capt * push * area))


@wp.kernel
def settle_map(
    prm: Ink, felt: Felt, state: wp.array(dtype=float), sd_map: wp.array2d(dtype=wp.vec3),
    sw_map: wp.array2d(dtype=wp.vec3), sd_acc: wp.array2d(dtype=wp.vec3), sw_acc: wp.array2d(dtype=wp.vec3),
    sink: wp.array(dtype=wp.vec3),
):
    """Per fibre-tip map pixel: this tick's changes, and the share sinking into the felt over its slip."""
    j, i = wp.tid()
    sd = wp.max(sd_map[j, i] + sd_acc[j, i], wp.vec3(0.0))
    sw = wp.max(sw_map[j, i] + sw_acc[j, i], wp.vec3(0.0))
    sd_acc[j, i] = wp.vec3(0.0)
    sw_acc[j, i] = wp.vec3(0.0)
    slip = state[0]
    gone_d = sd * (1.0 - wp.exp(-slip / prm.lam_m))
    gone_w = sw * (1.0 - wp.exp(-slip / prm.lam_mw))
    sd_map[j, i] = sd - gone_d
    sw_map[j, i] = sw - gone_w
    wp.atomic_add(sink, map_cell(felt, j, i), (gone_d + gone_w) * (felt.fres * felt.fres * 1.0e6))


@wp.kernel
def settle(load: wp.array(dtype=wp.vec3), load_acc: wp.array(dtype=wp.vec3), sink: wp.array(dtype=wp.vec3)):
    i = wp.tid()
    load[i] = wp.max(load[i] + load_acc[i] + sink[i], wp.vec3(0.0))
    load_acc[i] = wp.vec3(0.0)
    sink[i] = wp.vec3(0.0)


@wp.kernel
def bands(prm: Ink, felt: Felt, bins: wp.array(dtype=float), bow: wp.array(dtype=wp.vec3), bow_acc: wp.array(dtype=wp.vec3),
          pile_in: wp.array(dtype=wp.vec3)):
    """Per side and long-side bin: the debris band grows; a bin that stopped leading drops it, fall
    of it into the tray and the rest into pile_in (laid by the next tick's wipe)."""
    i = wp.tid()
    side = i // felt.ny
    b = i - side * felt.ny
    wave = bow[i] + bow_acc[i]
    bow_acc[i] = wp.vec3(0.0)
    out = wp.vec3(0.0)
    if bins[(1 + side) * felt.ny + b] > 0.0:
        out = wave * (1.0 - prm.fall)
        wave = wp.vec3(0.0)
    bow[i] = wave
    pile_in[i] = out


@wp.kernel
def dry(S: wp.array2d(dtype=float), decay: float, dirty: wp.array(dtype=wp.int32)):
    r, c = wp.tid()
    s = S[r, c]
    if s <= 0.0:
        return
    s = s * decay
    if s < 0.002:
        s = 0.0
    S[r, c] = s
    dirty[0] = 1


@wp.kernel
def board_texture(a: wp.array2d(dtype=float), b: wp.array2d(dtype=float), seed: int, res_mm: float, u0_mm: float,
                  top_mm: float, sigma_a: float):
    """The film's bond factor a (log-normal, sigma_a; patches 0.8-3 mm: the coating's wear and
    contamination) and the coating's pits (b, sparse): face millimetres x = u, y = -v."""
    r, c = wp.tid()
    x = u0_mm + (float(c) + 0.5) * res_mm
    y = top_mm + (float(r) + 0.5) * res_mm
    n = 0.6 * value_noise(seed, x / 0.8, y / 0.8) + 0.4 * value_noise(seed + 1, x / 3.0, y / 3.0)
    a[r, c] = wp.exp(sigma_a * 6.9 * (n - 0.5))  # this mix of value noise has a std of about 0.145
    pit = wp.randf(wp.rand_init(seed + 2, r * 7919 + c))
    b[r, c] = wp.max(b[r, c], 0.4 * smoothstep(0.996, 1.0, pit))


@wp.kernel
def stamp(
    points: wp.array(dtype=wp.vec4), dirs: wp.array(dtype=wp.vec2), grid: Grid, half: int,
    fibre: wp.array(dtype=float), fibre_step: float, phase: float, dryness: float,
    E: wp.array2d(dtype=float), Q: wp.array2d(dtype=float),
):
    """One marker tip contact (u, v, half width m, ink m^-1-ish) per point: each pixel keeps its
    deepest distance inside the stroke (E, m: the stroke's distance to its edge) and the most ink
    met (Q). A drying marker (``dryness``) lays its fibres' lines along the stroke (fibre, by the
    offset across it)."""
    k, ty, tx = wp.tid()
    s = points[k]
    col = int(wp.floor((s[0] - grid.u_min) / grid.res)) - half + tx
    row = int(wp.floor((grid.v_max - s[1]) / grid.res)) - half + ty
    if col < 0 or col >= grid.cols or row < 0 or row >= grid.rows:
        return
    du = grid.u_min + (float(col) + 0.5) * grid.res - s[0]
    dv = grid.v_max - (float(row) + 0.5) * grid.res - s[1]
    e = s[2] - wp.sqrt(du * du + dv * dv)
    if e <= -grid.res:
        return
    t = dirs[k]
    across = -du * t[1] + dv * t[0] + phase
    n = fibre.shape[0]
    j = int(wp.floor(across / fibre_step)) % n
    if j < 0:
        j = j + n
    wp.atomic_max(E, row, col, e)
    wp.atomic_max(Q, row, col, s[3] * (1.0 - dryness * (1.0 - fibre[j])))


@wp.kernel
def lay_ink(
    E: wp.array2d(dtype=float), Q: wp.array2d(dtype=float), F: wp.array2d(dtype=wp.vec3), S: wp.array2d(dtype=float),
    row0: int, col0: int, od: wp.vec3, ring: float, ring_w: float, res: float, wet: float,
):
    """A stroke's film: ink Q times the coffee ring's edge excess, the edge antialiased; the
    stroke adds to what is there (crossings darker), its wetness weighted by ink."""
    i, j = wp.tid()
    r = row0 + i
    c = col0 + j
    if r < 0 or c < 0 or r >= E.shape[0] or c >= E.shape[1]:
        return
    e = E[r, c]
    if e <= -res:
        return
    q = Q[r, c]
    E[r, c] = -1.0
    Q[r, c] = 0.0
    cover = wp.clamp(e / res + 0.5, 0.0, 1.0)
    add = od * (q * (1.0 + ring * wp.exp(-wp.max(e, 0.0) / ring_w)) * cover)
    f = F[r, c]
    fm = mean3(f)
    am = mean3(add)
    F[r, c] = f + add
    if fm + am > 0.0:
        S[r, c] = (S[r, c] * fm + wet * am) / (fm + am)


@wp.kernel
def lay_scratch(E: wp.array2d(dtype=float), b: wp.array2d(dtype=float), row0: int, col0: int, depth: float, res: float):
    i, j = wp.tid()
    r = row0 + i
    c = col0 + j
    if r < 0 or c < 0 or r >= E.shape[0] or c >= E.shape[1]:
        return
    e = E[r, c]
    if e <= -res:
        return
    E[r, c] = -1.0
    b[r, c] = wp.max(b[r, c], depth * wp.clamp(e / res + 0.5, 0.0, 1.0))


@wp.kernel
def age(F: wp.array2d(dtype=wp.vec3), G: wp.array2d(dtype=wp.vec3), b: wp.array2d(dtype=float), gamma: float,
        gamma_b: float, seed: int, res_mm: float, u0_mm: float, top_mm: float, patch_gain: float, patch_lo: float,
        patch_hi: float, patch_mm: float):
    """An old film left for days: a share of it bonds to the coating, in patches (where the coating
    is worn; none between them, so the ghost is broken) and more in scratches."""
    r, c = wp.tid()
    x = u0_mm + (float(c) + 0.5) * res_mm
    y = top_mm + (float(r) + 0.5) * res_mm
    patch = patch_gain * smoothstep(patch_lo, patch_hi, value_noise(seed, x / patch_mm, y / patch_mm))
    g = F[r, c] * wp.min(gamma * patch + gamma_b * b[r, c], 1.0)
    G[r, c] = G[r, c] + g
    F[r, c] = F[r, c] - g


class InkField(FieldBase):
    """The ink on the board and the felt's own state (one eraser) on the GPU (field.FieldBase)."""

    PARAMS, Params, TEXTURE = PARAMS, Ink, TEXTURE
    TABLES = ("eta_y", "mid_a", "mid_b", "fine_a", "fine_b", "phase_y", "dirt_a", "dirt_b", "dfine_a", "dfine_b",
              "streak", "wear_lo", "wear_hi")
    TRANSIENT = ("load_acc", "sink", "sd", "sw", "sd_acc", "sw_acc", "bow", "bow_acc", "pile_in", "state", "bins",
                 "force", "force_prev")
    WIPED = "erase_block"  # the means' key sim.report traces
    TAKES_UP = True  # the felt holds more ink after the wipe
    dry_every = BOARD["dry_every"]

    def __init__(self, grid, frame, felt, params=None, device="cuda:0", dt=1 / 240):
        super().__init__(grid, frame, felt, params, device)
        f, zeros = self.felt, self.zeros
        self.F, self.H, self.G = (zeros(*self.shape, dtype=wp.vec3) for _ in range(3))
        self.S, self.M, self.b, self.a, self.Q = (zeros(*self.shape) for _ in range(5))
        self.E = wp.full(self.shape, -1.0, dtype=float, device=device)
        self.step_stop = 0.02 * dt * 1000.0  # mm per tick: an edge slower than 2 cm/s stops leading
        self.load, self.sink, self.load_acc = (zeros(self.cells, dtype=wp.vec3) for _ in range(3))
        self.sd, self.sw, self.sd_acc, self.sw_acc = (zeros(f.fny, f.fnx, dtype=wp.vec3) for _ in range(4))
        self.bow, self.bow_acc, self.pile_in = (zeros(2 * f.ny, dtype=wp.vec3) for _ in range(3))
        self.state, self.bins = zeros(MOTION), zeros(EDGE * f.ny)
        self.felt_texture(self.seed)
        rng = np.random.default_rng(self.seed + 1)
        # The tip's fibres across a stroke, 0.3 mm apart: a drying marker skips some of them.
        self.fibre = wp.array(np.clip(0.55 + 0.6 * smooth_noise(rng, 64, 1.2, 1), 0.0, 1.0), dtype=float, device=device)

    def rim_mm(self):
        """The debris band's rim past the felt."""
        return self.prm.pile_mm

    def tables(self, rng, tx):
        """The long-side tables of one felt: worn grooves (eta_y, they stay) and two patterns (a, b) each
        of the 3 mm pressure noise, the fibre lines, the 8 mm dirt and its dirty fibres: the kernel turns
        between a and b as the felt travels, by phase_y (smooth along the felt), so lines come and go.
        They stay: the fibre bundles' uneven ink uptake (streak, mean 1) and the long edges' wear (m)."""
        n, step = self.felt.table_n, self.felt.table_step
        mm = 1e-3 / step  # table samples per mm
        y = (np.arange(n) + 0.5) * step  # m from the felt's -y end
        length = n * step
        fwhm = 1 / 2.355
        lines, pos = np.zeros(n), rng.uniform(0, tx["line_gap_mm"][1]) * 1e-3
        while pos < length:  # loaded fibre bundles: a line every 2-4 mm, of any strength
            sigma = rng.uniform(*tx["line_mm"]) * 1e-3 * fwhm
            lines += min(rng.exponential(1.0), tx["line_max"]) * np.exp(-0.5 * ((y - pos) / sigma) ** 2)
            pos += rng.uniform(*tx["line_gap_mm"]) * 1e-3
        loaded = np.zeros(n)
        for _ in range(rng.integers(*tx["bands"])):  # broad loaded bands
            centre, sigma = rng.uniform(0, length), rng.uniform(*tx["band_mm"]) * 1e-3 * fwhm
            loaded += rng.uniform(*tx["band_gain"]) * np.exp(-0.5 * ((y - centre) / sigma) ** 2)
        streak = (tx["line_floor"] + lines) * (tx["band_floor"] + loaded)
        corner = tx["corner_mm"] * 1e-3
        into = np.clip(corner - np.minimum(y, length - y), 0.0, None)
        rounded = corner - np.sqrt(np.maximum(corner**2 - into**2, 0.0))
        bow = tx["bow_mm"] * 1e-3 * (2 * y / length - 1) ** 2

        def wear():  # a long edge's wear: 0.75-3.6 mm, wandering along it, worn round, and the corners' rounding
            noise = np.abs(smooth_noise(rng, n, tx["wear_scale_mm"] * mm))
            return tx["wear_mm"] * 1e-3 * np.clip(0.25 + 0.6 * noise, 0, 1.2) + bow + rounded

        eta_y = grooves(rng, n, mm, tx["grooves"], tx["groove_depth"])
        mid, dirt = pair(rng, n, mm, tx["mid"], 3), pair(rng, n, mm, tx["dirt"], 8)
        return dict(eta_y=eta_y, mid_a=mid[0], mid_b=mid[1], fine_a=tx["fine"] * fibres(rng, n, mm),
                    fine_b=tx["fine"] * fibres(rng, n, mm), phase_y=2.5 * smooth_noise(rng, n, 5 * mm), dirt_a=dirt[0],
                    dirt_b=dirt[1], dfine_a=tx["dirt_fine"] * fibres(rng, n, mm),
                    dfine_b=tx["dirt_fine"] * fibres(rng, n, mm), streak=streak / streak.mean(), wear_lo=wear(),
                    wear_hi=wear())

    # ------------------------------------------------------------------ board
    def make_texture(self):
        g = self.grid
        wp.launch(board_texture, dim=self.shape, device=self.device, inputs=[
            self.a, self.b, int(self.seed), g.res * 1000.0, g.u_min * 1000.0, -g.v_max * 1000.0, BOARD["sigma_a"]])

    def _stamp(self, stroke, phase=0.0, dryness=0.0):
        """Stamp one stroke (dict(points (n, 2) u, v m, width (n,) m, ink (n,))) into E and Q; the
        rows and columns it reached (lo, hi)."""
        g = self.grid
        pts = np.asarray(stroke["points"], float)
        s, t, uv, tangent = self._resample(pts)
        hw = np.interp(t, s, np.asarray(stroke["width"], float)) / 2
        ink = np.interp(t, s, np.asarray(stroke.get("ink", np.ones(len(pts))), float))
        half = int(np.ceil(hw.max() / g.res)) + 2
        points = wp.array(np.c_[uv, hw, ink].astype(np.float32), dtype=wp.vec4, device=self.device)
        dirs = wp.array(tangent.astype(np.float32), dtype=wp.vec2, device=self.device)
        wp.launch(stamp, dim=(len(t), 2 * half + 1, 2 * half + 1), device=self.device, inputs=[
            points, dirs, g, half, self.fibre, 0.0003, float(phase), float(dryness), self.E, self.Q])
        return self._reach(uv, half)

    def write(self, strokes):
        """Marker strokes: dicts of points (n, 2) face u, v (m), width (n,) m, ink (n,) (1: a fresh
        marker's film), od (3,) the ink's optical density at ink 1, optional dryness (a drying
        marker's fibre lines, 0-1) and wet (the wet share it is laid with). A stroke lays one film
        (its stamps take the per-pixel maximum); strokes add."""
        rng = np.random.default_rng(len(strokes))
        for st in strokes:
            if len(st["points"]) < 2:
                continue
            lo, hi = self._stamp(st, rng.uniform(0, 0.02), st.get("dryness", 0.0))
            wp.launch(lay_ink, dim=(int(hi[0] - lo[0] + 1), int(hi[1] - lo[1] + 1)), device=self.device, inputs=[
                self.E, self.Q, self.F, self.S, int(lo[0]), int(lo[1]), wp.vec3(*st["od"]), WRITE["ring"],
                WRITE["ring_w"], self.grid.res, float(st.get("wet", 0.0))])

    def scratch(self, strokes):
        """Scratches in the coating: dicts of points (n, 2), width (n,), depth (0-1)."""
        for st in strokes:
            lo, hi = self._stamp(st)
            self.Q.zero_()
            wp.launch(lay_scratch, dim=(int(hi[0] - lo[0] + 1), int(hi[1] - lo[1] + 1)), device=self.device,
                      inputs=[self.E, self.b, int(lo[0]), int(lo[1]), float(st["depth"]), self.grid.res])

    def age(self, day=0, gamma=BOARD["gamma"], gamma_b=BOARD["gamma_b"]):
        """Days pass: a share of the film bonds to the coating (a ghost) and spreads into it
        (ghost_blur_mm), so a ghost is soft."""
        from scipy.ndimage import gaussian_filter

        g, B = self.grid, BOARD
        before = self.G.numpy()
        wp.launch(age, dim=self.shape, device=self.device, inputs=[
            self.F, self.G, self.b, float(gamma), float(gamma_b), int(self.seed) + 17 * (day + 1), g.res * 1000.0,
            g.u_min * 1000.0, -g.v_max * 1000.0, B["patch"], B["patch_lo"], B["patch_hi"], B["patch_mm"]])
        sigma = B["ghost_blur_mm"] * 1e-3 / g.res
        self.G.assign(before + gaussian_filter(self.G.numpy() - before, sigma=(sigma, sigma, 0)))

    def dry(self, dt):
        wp.launch(dry, dim=self.shape, device=self.device, inputs=[self.S, math.exp(-dt / BOARD["tau_dry"]), self.dirty])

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
            self.force, self.load, self.sd, self.sw, *(getattr(self, key) for key in self.TABLES), self.pile_in,
            self.state, self.bins, self.F, self.S, self.H, self.M, self.b, self.a,
            self.load_acc, self.sd_acc, self.sw_acc, self.bow_acc, self.dirty])
        wp.launch(settle_map, dim=(f.fny, f.fnx), device=self.device, inputs=[
            self.prm, f, self.state, self.sd, self.sw, self.sd_acc, self.sw_acc, self.sink])
        wp.launch(settle, dim=self.cells, device=self.device, inputs=[self.load, self.load_acc, self.sink])
        wp.launch(bands, dim=2 * f.ny, device=self.device, inputs=[self.prm, f, self.bins, self.bow, self.bow_acc, self.pile_in])

    # ------------------------------------------------------------------ host access
    def set_state(self, **arrays):
        """Host arrays by name: F, S, H, M, G, b, a, load."""
        for key, value in arrays.items():
            getattr(self, key).assign(np.asarray(value, np.float32))

    def state_dict(self):
        return {k: getattr(self, k).numpy() for k in ("F", "S", "H", "M", "G", "b", "a", "load")}

    def material(self):
        """(ink the felt holds, ink in the window), summed OD."""
        return float(self.load.numpy().sum()), float(self.F.numpy().sum() + self.H.numpy().sum())

    def means(self, L):
        """The board's means as ALE-R's run comparisons took them: the films (RGB optical density) over the window
        and the erase block."""
        F, H = self.F.numpy(), self.H.numpy()
        block = L.area(L.ERASE_BLOCK)
        return dict(F=float(F.mean()), H=float(H.mean()), S=float(self.S.numpy().mean()), M=float(self.M.numpy().mean()),
                    felt_load=float(self.load.numpy().mean()), erase_block=float((F[block] + H[block]).mean()))


# A felt cell with this much ink (OD mm^2) looks black: the felt's darkness is min(mean(load) / FELT_DARK, 1),
# 0.6 at the start, so the block's ink darkens it by 0.1-0.2.
FELT_DARK = 650.0
