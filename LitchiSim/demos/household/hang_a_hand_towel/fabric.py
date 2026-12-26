"""Terry-pile surface and hems in material coordinates on the solved cloth grid."""

import numpy as np
from PIL import Image
from scipy.interpolate import CubicHermiteSpline
from litchisim.core.demo_registry import repository_root


SUBDIVISIONS = 7


def interpolation(count):
    stations = np.arange(count)
    unit = np.eye(count)
    cubic = CubicHermiteSpline(stations, unit, np.gradient(unit, axis=0))
    return cubic(np.linspace(0, count - 1, (count - 1) * SUBDIVISIONS + 1))


def normalized(vectors):
    return vectors / np.maximum(np.linalg.norm(vectors, axis=-1, keepdims=True), 1e-12)


class TerrySurface:
    """Interpolate the physical panel and round the outer edge of its pile."""

    def __init__(self, material_grid, rail=None):
        self.rail = rail
        rows, columns, _ = material_grid.shape
        self.along = interpolation(rows)
        self.across = interpolation(columns)
        nr, nc = len(self.along), len(self.across)
        ids = np.arange(nr * nc).reshape(nr, nc)
        self.rim = np.concatenate(
            (ids[0, :-1], ids[:-1, -1], ids[-1, :0:-1], ids[:0:-1, 0])
        )
        # One ring follows the outermost warp or weft around the four hems.
        a, b = self.rim, np.roll(self.rim, -1)
        n = ids.size
        outer = 2 * n + np.arange(len(a))
        after = np.roll(outer, -1)
        i = ids[:-1, :-1].ravel()
        front = np.vstack(
            (
                np.column_stack((i, i + 1, i + nc + 1)),
                np.column_stack((i, i + nc + 1, i + nc)),
            )
        )
        self.faces = np.vstack(
            (
                front,
                front[:, ::-1] + n,
                np.column_stack((b, a, outer)),
                np.column_stack((b, outer, after)),
                np.column_stack((after, outer, a + n)),
                np.column_stack((after, a + n, b + n)),
            )
        )
        u, v = np.meshgrid(np.linspace(0, 1, nc), np.linspace(0, 1, nr))
        su, sv = u * (columns - 1), v * (rows - 1)
        col = np.minimum(su.astype(int), columns - 2)
        row = np.minimum(sv.astype(int), rows - 2)
        su, sv = su - col, sv - row
        base = row * columns + col
        self.corners = np.stack(
            (base, base + 1, base + columns, base + columns + 1), axis=-1
        )
        self.weights = np.stack(
            ((1 - sv) * (1 - su), (1 - sv) * su, sv * (1 - su), sv * su), axis=-1
        )
        uv = np.column_stack((u.ravel(), v.ravel()))
        self.uv = np.vstack((uv, uv, uv[self.rim]))
        width, length = np.ptp(material_grid[:, :, 0]), np.ptp(material_grid[:, :, 2])
        side = np.minimum(u, 1 - u) * width
        end = np.minimum(v, 1 - v) * length
        band = np.clip(np.minimum(end - 0.014, 0.034 - end) / 0.002, 0, 1)
        hem = np.clip(np.maximum(0.004 - side, 0.006 - end) / 0.002, 0, 1)
        self.loft = (0.00195 - 0.00075 * band - 0.00035 * hem)[:, :, None]

    def around_rail(self, points, clearance):
        """Reconstruct a curved skin in the gap between solved contact nodes."""
        if self.rail is None:
            return points
        center, axis, radius, half_length = self.rail
        distance = np.clip((points - center) @ axis, -half_length, half_length)
        radial = points - (center + distance[..., None] * axis)
        radial_length = np.linalg.norm(radial, axis=-1, keepdims=True)
        scale = np.maximum(
            (radius + clearance) / np.maximum(radial_length, 1e-12) - 1, 0
        )
        return points + radial * scale

    def supported_span(self, grid, physical):
        """Follow the round bar between contact nodes without crossing its axis."""
        if self.rail is None:
            return grid
        center, axis, radius, half_length = self.rail
        top = np.array([0.0, 0.0, 1.0]) - axis[2] * axis
        top = normalized(top)
        side = np.cross(top, axis)
        delta = physical - center
        phi = np.unwrap(
            np.unwrap(np.arctan2(delta @ side, delta @ top), axis=0), axis=1
        )
        angle = np.einsum("ijk,ijk->ij", self.weights, phi.ravel()[self.corners])
        delta = grid - center
        axial = delta @ axis
        planar = delta - axial[..., None] * axis
        distance = np.linalg.norm(planar, axis=-1)
        theta = np.arctan2(planar @ side, planar @ top)
        weight = np.clip((distance - radius - 0.002) / radius, 0, 1)
        angle += (
            weight**2
            * (3 - 2 * weight)
            * np.arctan2(np.sin(theta - angle), np.cos(theta - angle))
        )
        radius_at_sample = np.maximum(distance, radius + 0.0005)
        curved = (
            center
            + axial[..., None] * axis
            + radius_at_sample[..., None]
            * (np.sin(angle)[..., None] * side + np.cos(angle)[..., None] * top)
        )
        return np.where((np.abs(axial) <= half_length)[..., None], curved, grid)

    def sample(self, physical):
        # Interpolation passes through every simulated vertex. Surface folds and
        # swing come from the physical mesh, including at the free hems.
        strip = (self.along @ physical.reshape(len(physical), -1)).reshape(
            len(self.along), physical.shape[1], 3
        )
        grid = np.einsum("vc,rcd->rvd", self.across, strip)
        # Follow the round support between nodes and compress the pile locally.
        # The solved points, including any soft contact indentation, stay exact.
        grid = self.supported_span(grid, physical)
        grid[::SUBDIVISIONS, ::SUBDIVISIONS] = physical
        du = np.gradient(grid, axis=1)
        dv = np.gradient(grid, axis=0)
        normal = normalized(np.cross(du, dv))
        center = grid.reshape(-1, 3)[self.rim]
        tangent = normalized(np.roll(center, -1, axis=0) - np.roll(center, 1, axis=0))
        edge = normalized(np.cross(tangent, normal.reshape(-1, 3)[self.rim]))
        vertices = np.vstack(
            (
                (grid + normal * self.loft).reshape(-1, 3),
                (grid - normal * self.loft).reshape(-1, 3),
                center + edge * self.loft.reshape(-1, 1)[self.rim],
            )
        )
        normals = np.vstack((normal.reshape(-1, 3), -normal.reshape(-1, 3), edge))
        return self.around_rail(vertices, 0.00016), normals

    def register(self, frontend, grid):
        directory = repository_root() / "data/runtime/textiles/terry_hand_towel"
        with Image.open(directory / "loop_pile.jpg") as img:
            albedo = np.array(img.convert("RGB"))
        vertices, normals = self.sample(grid)
        frontend.add_deformable_mesh(
            "towel_weave",
            vertices,
            self.faces,
            solid=True,
            normals=normals,
            color=(1, 1, 1),
            texcoords=self.uv,
            albedo_texture=albedo,
        )
        frontend.set_source_metadata(
            "towel_weave",
            {
                "pbr": {
                    "roughness": 0.94,
                    "metallic": 0.0,
                    "normal_texture": str(directory / "loop_pile_normal_gl.jpg"),
                }
            },
        )

    def update(self, frontend, grid):
        vertices, normals = self.sample(grid)
        frontend.update_mesh("towel_weave", vertices, normals)
        frontend.update_pose("towel_weave", np.zeros(3), np.array([0.0, 0.0, 0.0, 1.0]))
