"""Render-only solids of the countertop soft-serve freezer (world frame), the lever (lever frame) and the cup.

Modelled on a single-head countertop freezer (Taylor C706 / Spaceman 6210 class): a brushed steel front with a pressed
splash recess, a moulded black door on a steel flange held by four star knobs, and a black drip tray with a slotted
steel grille. The spout stands 12 cm proud of the body so the hand fits behind the cup. The star cap is the physics'
own flow-path solid, and the tray top, cup walls and lever keep the simulated dimensions.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

from litchisim.render.ovrtx.solids import Part, creased, height_field, lathe, merge, smoothstep, tube, unit

from .geometry import ALONG_X, FACING_ROBOT, box, fillet, prism, rounded_rect
from .machine import FlowPath

BODY_X, HALF_WIDTH = .625, .200                   # front plane, and half the width
FRONT_Z, HEADER_Z = (.016, .479), .475            # front sheet, and the underside of the header above it
PANEL_SIZE = 2*HALF_WIDTH, FRONT_Z[1]-FRONT_Z[0]
DOOR_Z, DOOR_WIDTH, DOOR_HEIGHT, DOOR_DEPTH = .392, .164, .114, .083


def along_x(part, x, y, z) -> Part:
    """Place a part built along +z so that it runs along world +x from ``x``."""
    return part.moved((x, y, z), ALONG_X)


def turned(outline, radii, sections=48) -> Part:
    """A lathe part with rounded corners."""
    return lathe(fillet(outline, radii), sections)


def lobed(part, count, depth) -> Part:
    """Scale a turned part's radius by ``1 + depth*cos(count*angle)``: star knobs and uneven drips."""
    angle = np.arctan2(part.v[:, 1], part.v[:, 0])
    scale = 1+depth*np.cos(count*angle)
    slope = -count*depth*np.sin(count*angle)/scale
    x, y, z = part.n.T
    return part._replace(v=part.v*np.c_[scale, scale, np.ones_like(scale)], n=unit(np.c_[x+slope*y, y-slope*x, z]))


def star_knob(radius=.0135, depth=.020) -> Part:
    """A five-lobed hand screw, its face at z = 0 and its stud end at z = ``depth``."""
    outline = [(0., 0.), (radius*.93, 0.), (radius, .004), (radius*.94, depth*.62), (radius*.5, depth*.70), (radius*.42, depth),
               (0., depth)]
    return lobed(turned(outline, [0, .0025, .0015, .003, .002, .001, 0], 90), 5, .13)


def front_panel(y) -> Part:
    """The pressed front sheet centred on ``y``: bent vertical edges and a splash recess with a raised border."""
    a, z = np.linspace(-HALF_WIDTH, HALF_WIDTH, 250), np.linspace(*FRONT_Z, 290)
    A, Z = np.meshgrid(a, z)
    corner = .024
    qa, qz = np.abs(A)-(.140-corner), np.abs(Z-.1935)-(.1185-corner)
    outside = np.hypot(np.maximum(qa, 0), np.maximum(qz, 0))+np.minimum(np.maximum(qa, qz), 0)-corner
    depth = .013*smoothstep(-outside/.010)-.0014*np.exp(-((outside-.004)/.0035)**2)
    bend, turn = .010, np.maximum(np.abs(A)-(HALF_WIDTH-.010), 0)
    depth += bend-np.sqrt(np.maximum(bend**2-turn**2, 0))
    sheet = height_field(a, z, -depth)
    return sheet._replace(uv=(sheet.uv+[HALF_WIDTH, -FRONT_Z[0]])/PANEL_SIZE).moved((BODY_X, y, 0.), FACING_ROBOT)


def drips(tray, bars) -> Part:
    """Dried and half-melted drips of mix left on the grille by earlier serves."""
    rng = np.random.default_rng(17)
    parts = []
    for _ in range(7):
        r = .0013+.0026*rng.random()**2
        y = bars[rng.integers(3, len(bars)-3)]+.0034
        at = (tray['x'][0]+.05+.13*rng.random(), y+(.0034-min(r, .0032))*(2*rng.random()-1), tray['z']-.00005)
        s = np.linspace(0, np.pi/2, 8)
        drop = lobed(lathe(np.c_[r*np.cos(s), (.0005+.10*r)*np.sin(s)], 28), 3, .10+.18*rng.random())
        parts.append(drop.moved(at, Rotation.from_euler('z', np.pi*rng.random()).as_matrix()))
    return merge(parts)


def machine_parts(cfg):
    """(name, part, look) of the static machine in world coordinates."""
    flow = FlowPath(cfg['machine']['flow'])
    nozzle = np.asarray(cfg['machine']['nozzle'], float)
    nx, ny = nozzle[:2]
    parts = []

    def add(name, part, look):
        parts.append((name, part, look))

    y0, y1 = ny-HALF_WIDTH, ny+HALF_WIDTH
    add('front', front_panel(ny), 'panel')
    add('body', box((BODY_X+.016, y0+.002, .018), (BODY_X+.46, y1-.002, HEADER_Z)), 'grille')
    add('header', box((BODY_X-.034, y0-.003, HEADER_Z), (BODY_X+.462, y1+.003, HEADER_Z+.175), .007), 'header')
    add('header_underside', box((BODY_X-.026, y0+.004, HEADER_Z-.010), (BODY_X+.40, y1-.004, HEADER_Z-.002)), 'void')
    screw = turned([(0., 0.), (.0030, 0.), (.0036, .0016), (.0036, .0026)], [0, .0012, .0004, 0], 32)
    for k, (y, z) in enumerate(((y0+.012, HEADER_Z-.022), (y1-.012, HEADER_Z-.022), (y0+.012, .085), (y1-.012, .085))):
        add(f'screw_{k}', along_x(screw, BODY_X-.0016, y, z), 'polished')

    # Freezing-cylinder door.
    def plate(margin, corner, thickness, bevel, x):
        return along_x(prism(rounded_rect(DOOR_WIDTH+margin, DOOR_HEIGHT+margin, corner), 0., thickness, bevel), x, ny, DOOR_Z)
    door_x = BODY_X-.023-DOOR_DEPTH
    add('flange', plate(.019, .016, .022, .0035, BODY_X-.021), 'polished')
    add('gasket', plate(.003, .012, .004, .001, BODY_X-.0235), 'rubber')
    add('door', plate(0., .012, DOOR_DEPTH, .0055, door_x), 'black')
    washer = turned([(.004, 0.), (.0105, 0.), (.0105, .0015)], [0, .0005, 0])
    for k, (sy, sz) in enumerate(((-1, -1), (1, -1), (-1, 1), (1, 1))):
        y, z = ny+sy*(DOOR_WIDTH/2-.0165), DOOR_Z+sz*(DOOR_HEIGHT/2-.0165)
        add(f'knob_{k}', along_x(star_knob(), door_x-.0195, y, z), 'black')
        add(f'washer_{k}', along_x(washer, door_x-.0012, y, z), 'polished')
    collar = turned([(.0085, 0.), (.0085, .012), (.004, .012)], [0, .0015, 0])
    for k, dy in enumerate((-.036, .036)):     # prime plug and scraper
        add(f'collar_{k}', collar.moved((door_x+.024, ny+dy, DOOR_Z+DOOR_HEIGHT/2-.001)), 'nylon')

    # Draw valve: a moulded nose around the spout, its rear buried in the door.
    def nose(radius, z0, z1, bevel):
        a = np.linspace(np.pi/2, 1.5*np.pi, 33)
        back = door_x+.01-nx
        outline = np.r_[np.c_[radius*np.cos(a), radius*np.sin(a)], [[back, -radius], [back, radius]]]
        return prism(outline, z0, z1, bevel).moved((nx, ny, 0.))
    cap_top = nozzle[2]+flow.z_cap[1]
    z0, z1 = cap_top+.018, cap_top+.088
    add('valve_body', nose(.034, z0, z1, .005), 'black')
    for k, z in enumerate((z0+.010, z1-.014)):
        add(f'valve_rib_{k}', nose(.0362, z, z+.0045, .0014), 'black')
    add('valve_bush', turned([(.0135, 0.), (.0135, .011), (.0062, .011), (.0062, .009)], [0, .0016, .0006, 0], 64).moved(
        (nx, ny, z1-.0005)), 'nylon')
    add('valve_stem', turned([(.0052, 0.), (.0052, .020), (0., .020)], [0, .0012, 0]).moved((nx, ny, z1)), 'polished')
    spout = flow.r_port+cfg['machine']['flow']['wall']+.001
    add('spout', lathe([(spout, cap_top-.0005), (spout, z0+.002)], 128).moved((nx, ny, 0.)), 'polished')
    cap = dict(flow.solids())['cap']
    add('star_cap', creased(cap.vertices, cap.faces).moved(nozzle), 'cap')
    px, py, pz = cfg['lever']['pivot']
    add('clevis', box((px-.012, py-.012, pz-.03), (px+.012, py+.004, pz+.012)), 'polished')
    add('pin', along_x(turned([(0., 0.), (.0045, 0.), (.0045, .032)], [0, .0008, 0], 32), px-.016, py, pz), 'polished')

    # Drip tray with a slotted grille, whose top is the simulated tray plane.
    tray = cfg['machine']['tray']
    (x0, x1), (y0, y1), top = tray['x'], tray['y'], tray['z']
    x0, x1 = x0+.004, x1-.006
    centre = np.array([(x0+BODY_X)/2-.008, ny, 0.])
    size = np.array([BODY_X-x0+.038, y1-y0+.036])
    add('tray', prism(rounded_rect(*size, .030, 14), .003, top-.006, .005).moved(centre), 'black')
    rim = rounded_rect(*(size-.004), .028, 14)
    add('tray_rim', tube(np.c_[rim, np.full(len(rim), top-.005)]+centre, .0038, 16, closed=True), 'black')
    add('tray_well', box((x0, y0+.004, top-.0058), (x1, y1-.004, top-.0050)), 'void')
    bars = np.arange(y0+.0185, y1-.016, .0125)
    slats = [(x0, y0+.002, x1, y0+.014), (x0, y1-.014, x1, y1-.002), (x0, y0+.002, x0+.014, y1-.002),
             (x1-.014, y0+.002, x1, y1-.002), *((x0+.010, y, x1-.010, y+.0068) for y in bars)]
    for k, (xa, ya, xb, yb) in enumerate(slats):
        add(f'grille_{k}', box((xa, ya, top-.0025), (xb, yb, top), .0008), 'grille')
    add('drips', drips(tray, bars), 'residue')
    return parts


def lever_parts(lever):
    """(name, part, look) of the lever in its own frame: x along the arm, origin at the pivot."""
    tip = np.array([lever['length'], 0., 0.])
    radii = np.asarray(lever['knob_radii'], float)
    a = np.linspace(-np.pi/2, np.pi/2, 49)
    ball = lathe(np.c_[np.cos(a), np.sin(a)])
    ball = ball._replace(v=ball.v*radii, n=unit(ball.n/radii), uv=ball.uv*radii[0])
    hub = turned([(0., -.009), (.009, -.009), (.009, .009), (0., .009)], [0, .0012, .0012, 0], 64)
    return [('rod', tube([0.*tip, tip], lever['rod_radius'], 40), 'polished'), ('knob', ball.moved(tip), 'ball'),
            ('hub', hub.moved(rotation=[[1., 0., 0.], [0., 0., 1.], [0., -1., 0.]]), 'polished')]


def cup_parts(cup):
    """The paper cup drawn on the collision shell: printed outer wall, coated inner wall, rolled lip, recessed base."""
    wall, foot, rim, height = cup['collider_wall'], cup['bottom_radius'], cup['top_radius'], cup['height']
    outer = lathe([(foot, .0006), (rim, height)], 192)
    outer = outer._replace(uv=np.c_[outer.uv[:, 0]/(2*np.pi*rim), outer.v[:, 2]/height])     # turns and height of the print
    inner = turned([(rim-wall, height), (foot-wall+(rim-foot)*wall/height, wall), (0., wall)], [0, .0012, 0], 160)
    a, r = np.linspace(-.5*np.pi, 1.5*np.pi, 25), wall/2+.0003
    lip = lathe(np.c_[rim-wall/2+r*np.cos(a), height+r*np.sin(a)], 192)
    base = lathe([(0., .0035), (foot-.0012, .0035), (foot-.0012, .0006), (foot, .0006)], 128)
    return [('outer', outer, 'wrap'), ('inner', inner, 'board'), ('lip', lip, 'board'), ('base', base, 'board')]
