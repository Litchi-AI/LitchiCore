"""Robot motion for the wrap: per lead, the left hand comes in beside the lead, pinches its jacket and holds it
while the right hand's tweezers run the tool-space wrap (choreography.wrap_timeline), then lets go.

Hand poses come from the staging (config ``stage``): where along the lead the left hand pinches and how it is
rolled about the lead, and how the tweezers are tilted. The leads are aimed at where they hang (Fixture.seen_posts).
The arm references are solved offline along the whole timeline (continuous IK at the control rate) and tracked by
the cell's PD + feed-forward control.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from .cell import frame
from .choreography import Path, Ramp, ease, polar, wrap_timeline


def along(nodes, s_from_tip):
    """Point and unit tangent (towards the tip) at arc length s from the tip of a polyline."""
    seg = np.diff(nodes, axis=0)
    lens = np.linalg.norm(seg, axis=1)
    acc = np.cumsum(lens[::-1])
    k = int(np.searchsorted(acc, s_from_tip))
    i = len(seg) - 1 - k
    t = seg[i] / lens[i]
    return nodes[i] + t * (acc[k] - s_from_tip), t


def pinch_frame(t, roll_deg, yaw_deg=0.0):
    """Hand side g and squeeze axis s (normal to the lead tangent t): roll about the lead (0 = hand on +y, 90 = hand
    above), then yaw about the squeeze axis (the lead crosses the pinch obliquely, + towards its tip)."""
    up = np.array([0.0, 0.0, 1.0]) - t[2] * t
    up /= np.linalg.norm(up)
    left = np.cross(t, up)
    a = np.radians(roll_deg)
    g = np.cos(a) * left + np.sin(a) * up
    s = np.cross(g, t)
    b = np.radians(yaw_deg)
    return np.cos(b) * g + np.sin(b) * t, s


def lead_away(centerline, post) -> np.ndarray:
    """Horizontal unit vector along the lead towards its post (from 8 cm before the tip): the left hand is behind."""
    p, _ = along(centerline, 0.08)
    a = np.r_[(np.asarray(post) - p)[:2], 0.0]
    return a / np.linalg.norm(a)


def lean_rotation(tip, post, away, lean_deg, bias_deg, bias_az_deg, twist_deg, flip, lean_radius):
    """Tweezers frame leaning out from the post: z = up + tan(lean) * radial + tan(bias) * b, with b = ``away``
    turned by bias_az about the vertical (back from the left hand) and radial = the tip's horizontal offset from the
    post axis over max(|offset|, lean_radius) (nothing over the post, for the crimp). Swung without twist from a
    vertical tool whose jaw axis is ``twist`` from the normal to ``away``, so the wrist does not turn as the tip goes
    round."""
    d = np.r_[(np.asarray(tip) - np.asarray(post))[:2], 0.0]
    up = np.array([0.0, 0.0, 1.0])
    z = up + np.tan(np.radians(lean_deg)) * d / max(np.linalg.norm(d), lean_radius) \
        + np.tan(np.radians(bias_deg)) * Rotation.from_rotvec(np.radians(bias_az_deg) * up).apply(away)
    z /= np.linalg.norm(z)
    x0 = (-1 if flip else 1) * Rotation.from_rotvec(np.radians(twist_deg) * up).apply(np.cross(up, away))
    axis = np.cross(up, z)
    n = np.linalg.norm(axis)
    swing = Rotation.from_rotvec(axis / n * np.arcsin(min(n, 1.0))) if n > 1e-12 else Rotation.identity()
    return swing * Rotation.from_matrix(frame(x0, up))


class PoseTrack:
    """Minimum-jerk position and slerped orientation between timed keys."""

    def __init__(self, t0, p, r: Rotation):
        self.keys = [(float(t0), np.asarray(p, float), r)]

    def to(self, t1, p=None, r=None):
        _, p0, r0 = self.keys[-1]
        self.keys.append((float(t1), p0 if p is None else np.asarray(p, float), r0 if r is None else r))
        return self

    def hold(self, t1):
        return self.to(t1)

    def __call__(self, t):
        if t <= self.keys[0][0]:
            return self.keys[0][1].copy(), self.keys[0][2]
        for (t0, p0, r0), (t1, p1, r1) in zip(self.keys, self.keys[1:]):
            if t < t1:
                s = min(float(ease((t - t0) / max(t1 - t0, 1e-9))), 1.0)   # the quintic can round past 1
                rot = Slerp([0.0, 1.0], Rotation.concatenate([r0, r1]))(s)
                return p0 + s * (p1 - p0), rot
        return self.keys[-1][1].copy(), self.keys[-1][2]


class WrapPlan:
    """Timelines for wrapping the leads ``order`` from t_start (the robot already at its first approach poses)."""

    def __init__(self, cell, cfg: dict, seen_posts, centerlines, order, t_start: float):
        self.cell = cell
        st, w = cfg["stage"], cfg["wrap"]
        self.order = list(order)
        grip = cell.grip["left"]
        self.closure_open = float(st["left_open_closure"])
        self.closure_hold = float(st["left_hold_closure"])
        back = float(st["left_back_off"])
        self.left_closure = Ramp(self.closure_open)
        self.tool_r = []
        self.windows = []
        self.left_segments = []
        between = float(st["between_s"])
        push = float(st["push_start"])     # the tweezers wait above the lead until the pinch has settled
        lean_radius = float(w["lean_radius"])
        self.aims, self.offsets = [], []           # per lead: (aim time, fade-out start), measured tip offset
        t = t_start
        left = None
        tip_path = squeeze = None
        for n, k in enumerate(self.order):
            s_cfg = st["wires"][k]
            p0, tangent = along(centerlines[k], float(s_cfg["left"]["at"]))
            g, s = pinch_frame(tangent, float(s_cfg["left"]["roll"]), float(s_cfg["left"]["yaw"]))
            s = -s if s_cfg["left"]["flip"] else s
            p_tcp, r_tcp = grip.tcp_for(p0, s, g)
            approach = p_tcp + back * g
            if left is None:     # first lead: from above, clear of the device and the other leads
                left = PoseTrack(t - 0.8, approach + [0.0, 0.0, float(st["first_lift"])], r_tcp)
                left.to(t + 1.2, approach, r_tcp)
                self.t_first = t - 0.8
            else:
                left.to(t + 1.2, approach, r_tcp)
            left.to(t + 1.8, p_tcp, r_tcp).hold(t + 2.2)
            self.left_closure.to(t + 1.8, t + 2.2, self.closure_hold)
            rc = s_cfg["right"]
            if tip_path is not None:   # parked clear while the left hand re-grips, then above this lead's approach
                hover = polar(seen_posts[k], float(cfg["wires"][k]["side"]), w["approach_radius"], w["approach_deg"],
                              float(w["lift"]) - float(w["tip_below_axis"]) + float(st["hover"]))
                tip_path.hold(t + 1.2).line(t + 2.2, hover)
            path, sq, win = wrap_timeline(cfg, [seen_posts[k]], [float(cfg["wires"][k]["side"])], t + push,
                                             start=None if tip_path is None else tip_path.p)
            # horizontal direction from the left pinch to the post: the tweezers come and go on that side
            away = lead_away(centerlines[k], seen_posts[k])
            rt = (lambda t, post=seen_posts[k], away=away, rc=rc: lean_rotation(
                self.tip_path(t), post, away, float(rc["lean"]), float(rc["bias"]), float(rc["bias_az"]),
                float(rc["twist"]), bool(rc["flip"]), lean_radius))
            if tip_path is None:   # the tweezers too come down onto the first lead from above, from the far side
                lift = float(st["first_lift"])
                first = path.segs[0][2](0.0)
                tip_path = Path(first + [0.0, 0.0, lift] + float(st["reach_offset"]) * away)
                tip_path.hold(t - 0.8).line(t - 0.2, first + [0.0, 0.0, lift]).line(t + 0.4, first).hold(t + push)
                tip_path.segs += [seg for seg in path.segs if seg[0] >= t + push]
                tip_path.t, tip_path.p = path.t, path.p
                squeeze = sq
            else:   # append this lead's segments to the running path and schedule
                tip_path.segs += [seg for seg in path.segs if seg[0] >= t + push]
                tip_path.t, tip_path.p = path.t, path.p
                squeeze.t += sq.t[1:]
                squeeze.v += sq.v[1:]
            self.tool_r.append((t + push, rt))
            t_end = win[0][1]
            # the tweezers hover above the lead until t + push + 0.5, then come down where it is (aim) and keep that
            # offset for this lead until they have drawn away from it
            self.aims.append((t + push + 0.5, t_end + 0.4))
            self.offsets.append(np.zeros(3))
            release = t_end - 0.3
            self.left_closure.to(release, release + 0.3, self.closure_open)
            # the tweezers rise and draw away from the left hand before it backs off the released lead; before
            # another lead they move up and over to the right hand's own side, out of the left arm's sweep
            tip_path.line(t_end + 0.4, tip_path.p + [0.0, 0.0, 0.02] + 0.03 * away)
            if n + 1 < len(self.order):
                tip_path.line(t_end + 0.9, tip_path.p + np.asarray(st["park"], float))
            left.hold(t_end + 0.4).to(t_end + 0.9, p_tcp + back * g, r_tcp)
            # the left hand follows this lead's Cartesian track from its approach until it has backed off; between
            # leads it moves in joint space (it may change arm configuration)
            self.left_segments.append((self.t_first if n == 0 else t + 1.2, t_end + 0.9))
            self.windows.append((t, t_end))
            t = t_end + between
        self.left, self.tip_path, self.squeeze = left, tip_path, squeeze
        self.push_start = push
        self.t_end = t - between + 0.9

    def tip(self, t) -> np.ndarray:
        """Planned tweezers tip: the path plus each lead's measured offset, eased in over the descent and out while
        the tweezers draw away."""
        p = self.tip_path(t)
        for (t_aim, t_fade), off in zip(self.aims, self.offsets):
            p = p + off * float(ease((t - t_aim) / 0.4) - ease((t - t_fade) / 0.6))
        return p

    def aim(self, n: int, cell, seen_post) -> np.ndarray:
        """Where lead n's stripped end in front of the post actually is now, relative to where it was aimed: the
        tweezers come down to its measured height."""
        w = cell.fixture.wires[self.order[n]]
        line = w.centerline(cell.body_q)[:-1]
        bare = np.array([kind == "bare" for kind in w.kinds]) & (line[:, 0] < seen_post[0] - 0.0015)
        self.offsets[n] = np.array([0.0, 0.0, float(line[bare, 2].mean()) - seen_post[2]])
        self.lateral = float(line[bare, 1].mean()) - w.nodes[-1][1]     # sideways from the design line (logged)
        return self.offsets[n]

    def tool_rotation(self, t) -> Rotation:
        """The tweezers orientation of the current lead (leaning out from its post), blended into the next lead's
        while moving between leads."""
        r = self.tool_r[0][1](t)
        for t0, rot in self.tool_r[1:]:
            s = min(float(ease((t - (t0 - 1.0)) / 0.8)), 1.0)
            if s > 0:
                r = Slerp([0.0, 1.0], Rotation.concatenate([r, rot(t)]))(s)
        return r

    def targets(self, t):
        """(left TCP pose, right TCP pose) at time t."""
        lp, lr = self.left(t)
        rp, rr = self.cell.tcp_for_tool(self.tip(t), self.tool_rotation(t))
        return (lp, lr), (rp, rr)


def joint_trajectory(cell, targets, q_anchor: np.ndarray, t_anchor: float, t0: float, t1: float, rate: float):
    """Arm joint references at ``rate`` Hz from t0 to t1 by continuous IK, tracked forwards and backwards from an
    anchor configuration at t_anchor (the IK branch that suits the hardest part of the motion). ``targets(t)``
    gives the (left, right) TCP poses. Returns times, references (n, robot_nu) and the worst pose error per arm
    (m + rad/20, at time)."""
    times = np.arange(t0, t1 + 1e-9, 1.0 / rate)
    out = np.zeros((len(times), len(q_anchor)))
    worst = {"left": (0.0, None), "right": (0.0, None)}
    i_a = int(np.clip(np.searchsorted(times, t_anchor), 0, len(times) - 1))
    for order in (range(i_a, len(times)), range(i_a - 1, -1, -1)):
        q = q_anchor.copy() if order.start == i_a else out[i_a].copy()
        for i in order:
            for side, (p, r) in zip(("left", "right"), targets(times[i])):
                sol, err = cell.solve(side, p, r, q, iters=60)
                q[cell.arm[side]] = sol
                if err > worst[side][0]:
                    worst[side] = (err, round(float(times[i]), 3))
            out[i] = q
    return times, out, worst


def anchored_trajectory(cell, targets, q_home, anchors, t0, t1, rate, sides=("left", "right")):
    """joint_trajectory from the anchor time (of ``anchors``) whose globally solved configuration gives the
    smallest worst pose error of ``sides`` over the whole motion."""
    best = None
    for ta in anchors:
        qa = q_home.copy()
        for side, (p, r) in zip(("left", "right"), targets(ta)):
            qa[cell.arm[side]] = cell.global_solve(side, p, r, q_home)[0]
        result = joint_trajectory(cell, targets, qa, ta, t0, t1, rate)
        score = max(result[2][side][0] for side in sides)
        if best is None or score < best[0]:
            best = (score, result)
    return best[1]


# ---------------------------------------------------------------------------------------------- soldering poses
def _hook_radii(cfg):
    term, core = cfg["terminal"], float(cfg["wire_material"]["bundle_diameter"]) / 2
    post_r = float(term["post_radius"])
    return post_r, core, post_r + 2 * core + float(term["post_gap"])


def _around(z, roll_deg):
    """Frame with z and x horizontal (perpendicular to z), turned by roll about z."""
    x = np.cross([0.0, 0.0, 1.0], z)
    x = x / np.linalg.norm(x) if np.linalg.norm(x) > 1e-6 else np.array([1.0, 0.0, 0.0])
    return Rotation.from_rotvec(np.radians(roll_deg) * z) * Rotation.from_matrix(frame(x, z))


def hook_crossing(post, line, bare, az_deg):
    """Outermost crossing of the stripped lead's centreline with the vertical half-plane at az from the post axis:
    (radius, height), or None. ``bare`` flags the links (line[i] to line[i + 1]) that are stripped."""
    a = np.radians(az_deg)
    u, n = np.array([np.cos(a), np.sin(a)]), np.array([-np.sin(a), np.cos(a)])
    rel = np.asarray(line, float) - np.asarray(post, float)
    best = None
    for i in np.flatnonzero(bare[:len(rel) - 1]):
        da, db = rel[i, :2] @ n, rel[i + 1, :2] @ n
        if da * db > 0 or da == db:
            continue
        p = rel[i] + da / (da - db) * (rel[i + 1] - rel[i])
        if p[:2] @ u > 0 and (best is None or p[:2] @ u > best[0]):
            best = (float(p[:2] @ u), float(post[2] + p[2]))
    return best


def _seat(cell, post, line, bare, u, z_c, standoff):
    """Radius at which a tip sphere centred at height z_c, coming in along u, is ``standoff`` from the stripped
    strands or the post."""
    post_r, core, _ = _hook_radii(cell.cfg)
    tip_r = cell.iron.tip_radius
    a, b = np.asarray(line, float)[:-1][bare[:len(line) - 1]], np.asarray(line, float)[1:][bare[:len(line) - 1]]
    rho = 0.006
    while rho > post_r:
        c = np.asarray(post, float) + rho * u
        c[2] = z_c
        ab = b - a
        s = np.clip(np.einsum("ij,ij->i", c - a, ab) / np.einsum("ij,ij->i", ab, ab), 0.0, 1.0)
        gap = min(float(np.min(np.linalg.norm(c - (a + s[:, None] * ab), axis=1))) - core,
                  float(np.hypot(*(c - post)[:2])) - post_r) - tip_r
        if gap <= standoff:
            return rho
        rho -= 5e-6
    return post_r


def iron_frame(cell, post, az_deg, tilt_deg, roll_deg, hook, standoff=5e-5):
    """Iron pose (apex, rotation) with its tip against the outside of the hook in direction az from the post axis,
    the iron leaning outwards by tilt (z from the tip to the handle) and rolled about its axis. The tip is seated on
    the lead as it lies (``hook`` = (centreline, stripped links); the robot sees the joint): at the hook's height on
    that side, moved in until it meets the strands or the post."""
    outer = _hook_radii(cell.cfg)[2]
    a, b = np.radians(az_deg), np.radians(tilt_deg)
    u = np.array([np.cos(a), np.sin(a), 0.0])
    z = np.array([np.sin(b) * np.cos(a), np.sin(b) * np.sin(a), np.cos(b)])
    r = _around(z, roll_deg)
    tip_r = cell.iron.tip_radius
    cross = hook_crossing(post, *hook, az_deg)
    if cross is None:       # the lead does not reach that side: against the outside of a full hook
        centre = np.asarray(post, float) + (outer + tip_r + standoff) * u + [0.0, 0.0, 0.0002]
    else:
        z_c = cross[1] + 0.0002
        centre = np.asarray(post, float) + _seat(cell, post, *hook, u, z_c, min(standoff, 2e-5)) * u
        centre[2] = z_c
    return centre - tip_r * z, r


def feed_point(cell, tip_centre, hook, into_tip=2.5e-4, into_lead=-1e-4):
    """Solder-wire axis point at the crevice between the iron's tip (rounding centred at ``tip_centre``) and the
    stripped strand it touches: pressed 0.25 mm into the tip as the left hand pushes it (the wire melts there), held
    0.1 mm off the still-cold hook, which would draw the wire's heat; the molten bridge reaches the hook."""
    line, bare = hook
    line = np.asarray(line, float)
    a, b = line[:-1][bare[:len(line) - 1]], line[1:][bare[:len(line) - 1]]
    ab = b - a
    s = np.clip(np.einsum("ij,ij->i", tip_centre - a, ab) / np.einsum("ij,ij->i", ab, ab), 0.0, 1.0)
    pts = a + s[:, None] * ab
    lead = pts[np.argmin(np.linalg.norm(pts - tip_centre, axis=1))]
    _, core, _ = _hook_radii(cell.cfg)
    rs, tip_r = float(cell.cfg["solder_wire"]["radius"]), cell.iron.tip_radius
    d = float(np.linalg.norm(tip_centre - lead))
    w = (tip_centre - lead) / d
    n = np.array([0.0, 0.0, 1.0]) - w[2] * w
    n /= np.linalg.norm(n)
    el, ec = core + rs - into_lead, tip_r + rs - into_tip
    along = (el ** 2 - ec ** 2 + d ** 2) / (2 * d)
    return lead + along * w + np.sqrt(max(el ** 2 - along ** 2, 0.0)) * n


def stick_frame(cell, end, az_deg, elev_deg, roll_deg):
    """Solder stick pose (pinch point, rotation) with its end at ``end``, coming down from direction az at elevation
    elev, rolled about its axis."""
    a, e = np.radians(az_deg), np.radians(elev_deg)
    z = -np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])
    r = _around(z, roll_deg)
    free = float(cell.cfg["solder_wire"]["free_length"])
    return np.asarray(end, float) - free * z, r


class SolderPlan:
    """Timelines for soldering the joints ``order`` from t_start. Per joint (start t): the iron comes from 3 cm back
    along its axis and 2 cm up to the hook by t, the stick's end reaches the iron-joint junction at t + feed_in,
    stays there while it melts (the left hand advances the stick by the melted length) until t + feed_out, then
    both withdraw; the next joint starts ``pitch`` s later."""

    def __init__(self, cell, cfg: dict, posts, t_start: float, hooks):
        st = cfg["stage_solder"]
        self.cell, self.order = cell, list(st["order"])
        self.free0 = float(cfg["solder_wire"]["free_length"])
        tm = st["timing"]
        iron = PoseTrack(t_start - tm["approach"], np.zeros(3), Rotation.identity())
        end = PoseTrack(t_start - tm["approach"], np.zeros(3), Rotation.identity())
        self.windows = []
        t = t_start
        first = True
        for k in self.order:
            s = st["joints"][k]
            hook = hooks[k]
            contact, ri = iron_frame(cell, posts[k], s["iron"]["az"], s["iron"]["tilt"], s["iron"]["roll"], hook)
            iz = ri.apply([0.0, 0.0, 1.0])
            away_i = contact + 0.03 * iz + [0.0, 0.0, 0.02]
            # across the crevice between the seated tip and the hook, a little past it: the tip presses on the
            # wire's side behind its end
            junction = feed_point(cell, contact + cell.iron.tip_radius * iz, hook)
            _, rs = stick_frame(cell, junction, s["stick"]["az"], s["stick"]["elev"], s["stick"]["roll"])
            sz = rs.apply([0.0, 0.0, 1.0])
            junction = junction + float(cfg["solder_wire"]["past_crevice"]) * sz
            away_s = junction - 0.02 * sz + [0.0, 0.0, 0.01]
            if first:
                iron = PoseTrack(t - tm["approach"], away_i, ri)
                end = PoseTrack(t - tm["approach"], away_s, rs)
                first = False
            else:
                iron.to(t - tm["approach"], away_i, ri)
                end.to(t + tm["feed_in"] - tm["stick_in"], away_s, rs)
            iron.to(t, contact, ri).hold(t + tm["iron_out"]).to(t + tm["iron_out"] + tm["withdraw"], away_i, ri)
            end.hold(t + tm["feed_in"] - tm["stick_in"]).to(t + tm["feed_in"], junction, rs) \
                .hold(t + tm["feed_out"]).to(t + tm["feed_out"] + tm["withdraw"], away_s, rs)
            self.windows.append((t - tm["approach"], t + tm["iron_out"] + tm["withdraw"]))
            t += tm["pitch"]
        self.iron, self.end = iron, end
        self.t_end = t - tm["pitch"] + tm["iron_out"] + tm["withdraw"]

    def iron_pose(self, t) -> np.ndarray:
        p, r = self.iron(t)
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = r.as_matrix(), p
        return T

    def stick(self, t, consumed: float):
        """(pinch point, rotation) of the stick with ``consumed`` m melted off its end so far."""
        e, r = self.end(t)
        z = r.apply([0.0, 0.0, 1.0])
        return e - (self.free0 - consumed) * z, r

    def targets(self, t, consumed: float):
        """(left TCP pose, right TCP pose) at time t."""
        pinch, rs = self.stick(t, consumed)
        p, r = self.iron(t)
        return self.cell.tcp_for_stick(pinch, rs), self.cell.tcp_for_tool(p, r)
