"""The laundry room around the recorded action, written as one render-only USD layer.

The layer composes above the capture. It gives the recorded meshes finishes, smooth normals and texture coordinates,
and adds a static room, its lights and a film camera. It never writes points or poses of a recorded object.
Distances are metres. The recorded floor is z = -0.20 and the bench top z = 0.034.
"""

from pathlib import Path

import numpy as np
from pxr import Sdf, UsdGeom, UsdLux, UsdShade, Usd, Vt
from scipy.ndimage import gaussian_filter
from scipy.spatial.transform import Rotation

from litchisim.render.ovrtx.film import area_light, film_camera, new_stage, omni_surface, vec3, write_mesh
from litchisim.render.ovrtx.solids import box_uv, crease_normals, creased, lathe, merge, rounded_box, tube, unit

from . import maps
from .garment import WIDTH
from .textile import knitted_surface

RUNTIME = Path(__file__).resolve().parents[3]/'data/runtime'
PHOTO = RUNTIME/'sets/home_rooms/textures'
TERRY = RUNTIME/'textiles/terry_hand_towel'
FLOOR = -.20
CAMERA = dict(eye=(-.33, -.35, .43), aim=(.055, .010, .187), focus=(0., 0., .19), lens_mm=41., f_stop=14.)


def turn(x=0., y=0., z=0.):
    """Rotation matrix for degrees about the fixed x, y and z axes, in that order."""
    return Rotation.from_euler('xyz', (x, y, z), degrees=True).as_matrix()


def photo(name):
    """Inputs of a photographed finish from the shared home set."""
    folder = PHOTO/name
    return dict(diffuse_reflection_color_image=folder/f'{name}_diff_2k.jpg',
                specular_reflection_roughness_image=folder/f'{name}_rough_2k.jpg',
                geometry_normal_image=folder/f'{name}_nor_gl_2k.jpg')


class Room:
    """The layer being written, with its named finishes and the added parts for the clearance check."""

    def __init__(self, path, frames, fps):
        self.stage = new_stage(path, frames=frames, fps=fps)
        self.finishes, self.props = {}, {}

    def look(self, name, color=None, rough=None, specular=.5, tile=1., **inputs):
        """Define a finish from values or map inputs; one map tile covers ``tile`` metres."""
        if color is not None:
            inputs['diffuse_reflection_color'] = color
        if rough is not None:
            inputs['specular_reflection_roughness'] = rough
        inputs = dict(diffuse_reflection_weight=1., specular_reflection_weight=specular) | inputs
        self.finishes[name] = omni_surface(self.stage, f'/World/Looks/{name}', **inputs), tile

    def add(self, finish, *parts, name=None):
        material, tile = self.finishes[finish]
        part, name = merge(parts), name or f'{finish}_{len(self.props)}'
        self.props[name] = part
        write_mesh(self.stage, f'/World/Laundry/{name}', *part, material, tile=tile)

    def light(self, name, size, eye, target, intensity, color):
        area_light(self.stage, f'/World/Lights/{name}', size, eye, target, intensity, color)

    def dress(self, name, finish, normals, uv=None):
        """Bind a finish to a recorded mesh and author its shading normals and coordinates, one row per corner."""
        material, tile = self.finishes[finish]
        mesh = UsdGeom.Mesh(self.stage.OverridePrim(f'/World/{name}/Geometry'))
        corner = np.ndim(normals) == 3
        mesh.CreateNormalsAttr().Set(vec3(np.reshape(normals, (-1, 3))))
        mesh.SetNormalsInterpolation(UsdGeom.Tokens.faceVarying if corner else UsdGeom.Tokens.vertex)
        if uv is not None:
            st = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar('st', Sdf.ValueTypeNames.TexCoord2fArray,
                                                         UsdGeom.Tokens.faceVarying)
            st.Set(Vt.Vec2fArray.FromNumpy(np.ascontiguousarray(np.reshape(uv, (-1, 2))/tile, np.float32)))
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)


def recorded_mesh(root, item):
    """Points and triangles of one captured object."""
    stage = Usd.Stage.Open(str(root/item['asset']))
    mesh = UsdGeom.Mesh(stage.GetPrimAtPath('/Asset/Geometry'))
    return np.array(mesh.GetPointsAttr().Get(), float), np.array(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)


def around(p, radius):
    """Coordinates (arc, axis) in metres of triangle corners (n, 3, 3) on a round part along z."""
    a = np.arctan2(p[..., 1], p[..., 0])
    a = np.where(a-a[:, :1] > np.pi, a-2*np.pi, np.where(a-a[:, :1] < -np.pi, a+2*np.pi, a))
    return np.dstack([a*radius, p[..., 2]])


def paper_uv(p, n):
    """Place the rolled face and the two ends of the barrel in the paper atlas of ``maps.paper_maps``."""
    side = around(np.dstack([p[..., 1], -p[..., 0], p[..., 2]]), 1/(2*np.pi))
    side[..., 1] = 1-(.5-side[..., 1]/WIDTH)*maps.SIDE/maps.PAPER
    pixel = 1e3*maps.PAPER_MM*p[..., :2]
    end = np.dstack([maps.CAP/2+pixel[..., 0], maps.CAP/2+pixel[..., 1]])/maps.PAPER
    return np.where((abs(n[..., 2]) > .7)[..., None], end, side)


def sleeve_normals():
    """Shading normals of the sleeve without its coarse stitch relief, which the normal map draws at full detail."""
    points, _, recorded, uv, _ = knitted_surface()
    grid = points.reshape(245, 201, 3)
    ring = np.concatenate([grid[:, -9:-1], grid, grid[:, 1:9]], 1)
    ring = np.dstack([gaussian_filter(ring[..., k], (3, 2.5), mode='nearest') for k in range(3)])
    smooth = unit(np.cross(np.gradient(ring, axis=1), np.gradient(ring, axis=0)))[:, 8:-8].reshape(-1, 3)
    cuff = np.clip((.134-uv[:, 1:])/.012, 0, 1)
    return unit(cuff*recorded+(1-cuff)*smooth)


def define_finishes(room, folder):
    look = room.look
    paper, moulded = maps.paper_maps(folder), maps.moulded_maps(folder)
    look('sleeve', **maps.sleeve_maps(folder), specular=.25)
    look('knit', **maps.knit_tile(folder), specular=.25, tile=.098)
    look('paper', **paper, specular=.6)
    look('seam', (.47, .445, .385), .75, .3)
    look('card', (.33, .235, .14), .85, .2)
    look('bore', (.035, .032, .028), .7, .2)
    look('steel', (.56, .57, .56), .28, 1., metalness=1.)
    look('handle', (.045, .155, .165), **moulded, specular=.7, tile=.06)
    look('shell', (.60, .60, .585), **moulded, specular=.6, tile=.06)
    look('fingertip', (.30, .47, .60), .52, .4)
    look('linen', **maps.linen_maps(folder), specular=.2, tile=.15)
    look('walnut', **photo('walnut_veneer'), tile=.8)
    look('painted', (.30, .325, .30), **moulded, specular=.4, tile=.3)
    look('planks', **photo('wood_floor'), tile=1.6)
    look('plaster', **photo('painted_plaster_wall'), specular=.2, tile=1.5)
    look('tile', **maps.tile_maps(folder), specular=.8, tile=.6)
    look('enamel', (.62, .63, .62), .24, .7)
    look('trim', (.33, .34, .35), .32, .9, metalness=.8)
    look('rubber', (.03, .032, .034), .55, .4)
    look('glass', (.012, .014, .017), .06, 1.)
    for name, color in dict(cream=(.56, .52, .43), sage=(.175, .235, .215), clay=(.275, .190, .150)).items():
        look(name, **maps.terry_map(folder, name, color, TERRY/'loop_pile.jpg'), rough=.95, specular=.1,
             geometry_normal_image=TERRY/'loop_pile_normal_gl.jpg', tile=(.24, .432))
    look('willow', (.31, .222, .140), .62, .35)
    look('bottle', (.055, .22, .34), .28, .6)
    look('label', (.66, .66, .61), .5, .4)
    look('cap', (.60, .57, .49), .33, .5)


def dress_recording(room, root, manifest):
    """Finish every captured mesh except the lint, which keeps its recorded colours."""
    fixed = dict(handle=('handle', 50), spindle=('steel', 40), adhesive=('paper', 40), paper_edge=('seam', 60),
                 core_0=('card', 40), core_1=('card', 40), bore_0=('bore', 40), bore_1=('bore', 40),
                 upper_sleeve=('knit', 60), cuff=('knit', 60), seat=('linen', 40), back=('linen', 40),
                 wood_rail=('walnut', 40), floor=('planks', 40))
    for item in manifest['objects']:
        name = item['prim_name']
        if name == 'sweater_knit':
            room.dress(name, 'sleeve', sleeve_normals())
            continue
        if name.endswith('_skin'):
            finish, angle = 'fingertip' if '_tip_sensor' in name else 'shell', 32
        elif name in fixed:
            finish, angle = fixed[name]
        else:
            continue
        v, f = recorded_mesh(root, item)
        n, p = crease_normals(v, f, angle), v[f]
        if name == 'adhesive':
            uv = paper_uv(p, n)
        elif finish == 'knit':
            uv = around(p, .043)
        else:
            uv = box_uv(p.reshape(-1, 3), n.reshape(-1, 3))
        room.dress(name, finish, n, uv)


def add_bench(room):
    """Welted seams, legs and an arm bracket for the recorded seat, back and rail."""
    def welt(x, y, z):
        corners = np.array([(-x, y[0], z), (x, y[0], z), (x, y[1], z), (-x, y[1], z)])
        path = np.concatenate([np.linspace(a, b, 40, endpoint=False) for a, b in zip(corners, np.roll(corners, -1, 0))])
        return tube(path, .0032, 10, closed=True)
    room.add('linen', welt(.235, (-.26, .30), .033), welt(.235, (-.26, .30), -.017), name='seat_welt')
    front = welt(.259, (0., .496), 0.)
    room.add('linen', front.moved((0, .3225, .039), turn(x=90)), front.moved((0, .3615, .039), turn(x=90)), name='back_welt')
    legs = [rounded_box((.034, .034, .150), (x, y, -.125), .003) for x in (-.205, .205) for y in (-.225, .265)]
    rails = [rounded_box((.44, .020, .032), (0, y, -.034), .003) for y in (-.225, .265)]
    rails += [rounded_box((.020, .48, .032), (x, .02, -.034), .003) for x in (-.205, .205)]
    posts = [rounded_box((.026, .026, .031), (-.19, y, .0465), .002) for y in (-.18, .27)]
    room.add('walnut', *legs, *rails, *posts, name='bench_frame')


def add_washer(room, x, y):
    """A front-loading washer that faces -x; its front stands at ``x``."""
    room.add('enamel', rounded_box((.58, .596, .80), (x+.29, y, FLOOR+.45), .012, 4), name='washer')
    room.add('rubber', rounded_box((.53, .56, .05), (x+.29, y, FLOOR+.025), .003), name='washer_plinth')
    face = turn(y=-90)
    centre = np.array([x, y, FLOOR+.43])
    a = np.linspace(0, np.pi, 14)
    ring = lathe(np.r_[[(.215, -.004)], np.c_[.193+.022*np.cos(a), .012+.022*np.sin(a)], [(.171, -.004)]], 96)
    room.add('trim', ring.moved(centre, face), name='washer_door')
    b = np.linspace(0, 1, 12)
    dome = lathe(np.c_[.172*np.cos(b*np.pi/2), .006+.030*np.sin(b*np.pi/2)], 96)
    room.add('glass', dome.moved(centre, face), name='washer_glass')
    room.add('trim', rounded_box((.018, .030, .090), centre+(-.034, -.190, 0), .006, 3), name='washer_handle')
    room.add('enamel', rounded_box((.006, .150, .085), (x-.003, y+.19, FLOOR+.115), .003), name='washer_filter')


def add_cabinet(room, x, y, width):
    """A low painted cupboard beside the washer, flush with its front."""
    room.add('plaster', rounded_box((.55, width, .06), (x+.29, y, FLOOR+.03), .002), name='cabinet_plinth')
    doors = [rounded_box((.55, width/2-.003, .74), (x+.275, y+k*width/4, FLOOR+.43), .003) for k in (-1, 1)]
    room.add('painted', *doors, name='cabinet')
    room.add('trim', *[rounded_box((.022, .010, .16), (x-.012, y+k*.028, FLOOR+.52), .004, 3) for k in (-1, 1)],
             name='cabinet_pulls')


def folded_layer(width, depth, thick, rng):
    """One soft layer of a folded towel: rolled edges and shallow dents."""
    r, turns = thick/2, np.linspace(-np.pi/2, np.pi/2, 9)
    flat = np.linspace(-(depth/2-r), depth/2-r, 26)
    ring = np.vstack([np.c_[flat, np.full(26, -r)], np.c_[depth/2-r+r*np.cos(turns), r*np.sin(turns)][1:-1],
                      np.c_[flat[::-1], np.full(26, r)], np.c_[-(depth/2-r)-r*np.cos(turns), -r*np.sin(turns)][1:-1]])
    end = r*np.sin(np.linspace(0, np.pi/2, 7))
    x = np.r_[-(width/2-r)-end[::-1], np.linspace(-(width/2-r), width/2-r, 36)[1:-1], width/2-r+end]
    inset = np.maximum(abs(x)-(width/2-r), 0)/r
    round_off = np.sqrt(np.maximum(1-inset**2, .02))
    v = np.array([(a, y-np.sign(y)*r*(1-k), z*k) for a, k in zip(x, round_off) for y, z in ring])
    for wave, phase in zip(rng.uniform(-24, 24, (5, 2)), rng.uniform(0, 6.3, 5)):
        v[:, 2] += .0018*np.sin(v[:, :2] @ wave+phase)
    count = len(ring)
    i, j = (k.ravel() for k in np.mgrid[:len(x)-1, :count])
    a, b = i*count+j, i*count+(j+1) % count
    f = np.concatenate([np.c_[a, a+count, b+count], np.c_[a, b+count, b]])
    f = np.concatenate([f, [(0, k, k+1) for k in range(1, count-1)],
                        [((len(x)-1)*count, (len(x)-1)*count+k+1, (len(x)-1)*count+k) for k in range(1, count-1)]])
    return creased(v, f, 70)


def add_basket(room, x, y, angle):
    """An open willow basket with folded towels that rise above its rim."""
    half, height, stakes = np.array((.205, .150)), .235, 44
    t = np.linspace(0, 2*np.pi, 353)[:-1]
    c, s = np.cos(t), np.sin(t)

    def outline(z, offset=0.):
        flat = np.c_[np.sign(c)*abs(c)**(2/4.6)*half[0], np.sign(s)*abs(s)**(2/4.6)*half[1]]*(1+.12*z/height)
        return flat+np.c_[c, s]*np.broadcast_to(offset, len(t))[:, None]

    rng = np.random.default_rng(4310)
    rows = []
    for k in range(25):
        weave = .0034*np.sin(stakes/2*t+np.pi*(k % 2))
        z = .008+k*.0090+.0006*np.sin(3*t+rng.uniform(0, 6.3))
        rows.append(tube(np.c_[outline(.008+k*.0090, weave), z], .0041*rng.uniform(.9, 1.08), 8, closed=True))
    for k in range(0, len(t), len(t)//stakes):
        rows.append(tube(np.array([(*outline(h)[k], h) for h in np.linspace(0, height-.004, 6)]), .0030, 7))
    for phase in (0, np.pi):                        # a two-strand rope border
        twist = 40*t+phase
        rows.append(tube(np.c_[outline(height, .0036*np.cos(twist)), height+.0036*np.sin(twist)], .0044, 8, closed=True))
    frame = turn(z=angle)
    base = np.array((x, y, FLOOR))
    room.add('willow', *[p.moved(base, frame) for p in rows], name='basket')
    room.add('card', rounded_box((.36, .26, .008), (0, 0, .006), .003).moved(base, frame), name='basket_floor')
    room.add('cream', rounded_box((.375, .270, .15), (0, 0, .085), .03, 5).moved(base, frame), name='towel_heap')
    for finish, low, skew, shift in (('cream', .160, 2, 0), ('sage', .213, -3, .004), ('clay', .266, 4, -.006)):
        layers = [folded_layer(.340-.003*k, .240-.004*k, .0185, rng).moved((shift, .003*k, low+.0092+.0172*k))
                  for k in range(3)]
        room.add(finish, *[p.moved(base, frame @ turn(z=skew)) for p in layers], name=f'towel_{finish}')


def add_bottle(room, name, x, y, angle, size, finish, cap):
    """A detergent bottle: a flat oval body with a shoulder, a wrapped label and a ribbed cap."""
    width, depth, height = size
    t = np.linspace(0, 2*np.pi, 97)
    z = np.array([0, .004, .012, .30, .62, .72, .80, .86, .89])*height
    grow = np.array([.90, .97, 1, 1, 1, .93, .70, .42, .36])
    ring = np.c_[np.sign(np.cos(t))*abs(np.cos(t))**.72*width/2, np.sign(np.sin(t))*abs(np.sin(t))**.72*depth/2]

    def loft(heights, scale):
        v = np.array([(*(g*p), h) for h, g in zip(heights, scale) for p in ring])
        a = (np.arange(len(heights)-1)[:, None]*97+np.arange(96)).ravel()
        f = np.concatenate([np.c_[a, a+1, a+98], np.c_[a, a+98, a+97]])
        return creased(v, f, 60)

    base, frame = np.array((x, y, FLOOR)), turn(z=angle)
    fine = np.linspace(0, .89*height, 60)
    room.add(finish, loft(fine, np.interp(fine, z, grow)).moved(base, frame), name=name)
    band = np.linspace(.16, .58, 8)*height
    room.add('label', loft(band, np.full(8, 1.006)).moved(base, frame), name=f'{name}_label')
    r = .20*width
    room.add(cap, lathe([(r, .87*height), (r, .985*height), (.93*r, height), (0, height)], 48).moved(base, frame),
             name=f'{name}_cap')


def add_room(room):
    """Tiled walls that meet behind the washer, a skirting board and the laundry in front of them."""
    room.add('tile', rounded_box((.04, 2.9, 1.5), (1.40, .1, FLOOR+.75), .001), name='wall_right')
    room.add('tile', rounded_box((2.9, .04, 1.5), (-.03, 1.56, FLOOR+.75), .001), name='wall_back')
    add_washer(room, .76, .36)
    add_cabinet(room, .76, 1.06, .78)
    add_cabinet(room, .76, -.36, .82)
    add_basket(room, .545, .10, 78)
    add_bottle(room, 'detergent', .585, .560, 65, (.165, .085, .270), 'bottle', 'cap')
    add_bottle(room, 'softener', .640, .720, 40, (.120, .070, .230), 'label', 'bottle')


def add_lights(room):
    """Daylight from a window at the left rakes across the knit; the ceiling and the room return a weak fill."""
    room.light('Window', (.50, .68), (-1.25, .02, 1.10), (0., 0., .18), 27500., (1., .955, .885))
    room.light('Ceiling', (1.3, 1.3), (.45, .35, 1.90), (.45, .35, 0.), 800., (1., .93, .84))
    room.light('Washer', (.7, .5), (.05, 1.0, 1.25), (.76, .45, .05), 2600., (1., .92, .82))
    dome = UsdLux.DomeLight.Define(room.stage, '/World/Lights/Bounce')
    dome.CreateIntensityAttr(90.)
    dome.CreateColorAttr((.90, .95, 1.))


def write_layer(folder, root, manifest, *, camera=None):
    """Write maps and the environment layer for a loaded bundle; ``camera`` replaces the lens of the named camera prim."""
    folder.mkdir(parents=True, exist_ok=True)
    path = folder/'laundry.usdc'
    room = Room(path, int(manifest['frames']), float(manifest['fps']))
    define_finishes(room, folder)
    dress_recording(room, root, manifest)
    add_bench(room)
    add_room(room)
    add_lights(room)
    if camera is not None:
        film_camera(room.stage, f'/World/{camera}', CAMERA['eye'], CAMERA['aim'], CAMERA['focus'], CAMERA['lens_mm'],
                    CAMERA['f_stop'])
    room.stage.Save()
    return path, room
