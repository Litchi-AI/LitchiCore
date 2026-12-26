"""Quasistatic brush contact in a local plane using the supported-beam compliance."""

import numpy as np

from litchisim.engine.backend.custom.beam import SupportedBeam

from .scene import ROOT, SIZE, TIP, WELLS, M

# A round wash brush tapers to a slightly rounded point.
grid = np.arange(-5, 6) / 5.0
u, v = np.meshgrid(grid, grid)
disk = u * u + v * v <= 1.0
Y, Z = u[disk], v[disk]
RAD = Y**2 + Z**2
COUNT = len(Y)
SOCKETS = np.column_stack((np.full(COUNT, -ROOT), Y * 3.84, Z * 3.84)) * M
TIPS = np.column_stack((-TIP + 6.75 * RAD, Y * 3.65, Z * 3.65)) * M
LENGTH = (TIP - ROOT) * M


def beam(young):
    # Symmetry at midspan gives the transverse compliance of two cantilevers in parallel.
    radius = 0.0000725
    area = 1240 * np.pi * radius**2
    model = SupportedBeam(
        np.linspace(-LENGTH, LENGTH, 25),
        (0, 24),
        bending_rigidity_nm2=young * area * radius**2 / 4,
        shear_rigidity_n=(5 / 6) * young * area / (2 * 1.38),
    )
    test = model.point_load_response(np.zeros(25), 12)
    k = 0.5 / test.compliance / COUNT * (LENGTH / (SOCKETS[:, 0] - TIPS[:, 0])) ** 3
    return k, 1 - test.unit.deflection_m[12:] / test.compliance


class Contact:
    def __init__(self, m, young):
        self.k, _ = beam(young)
        self.brush, self.paper, self.tray = [
            m.body(n).id for n in ("brush", "paper", "tray")
        ]
        self.wells = WELLS * M
        self.towel = m.body("blotter").id

    def step(self, d):
        b = self.brush
        mat = d.xmat[b].reshape(3, 3)
        axis = mat[:, 0]
        tips = TIPS @ mat.T + d.xpos[b]
        d.xfrc_applied[b : self.towel + 1] = 0
        if tips[:, 2].min() > 0.016:
            return
        # At this scale the end of the bundle fits inside one pan. Retain
        # backing contact outside the wells and exclude it from the wet area.
        tray = self.tray
        local = (tips[COUNT // 2] - d.xpos[tray]) @ d.xmat[tray].reshape(3, 3)
        pan = -2
        towel = (tips[COUNT // 2] - d.xpos[self.towel]) @ d.xmat[self.towel].reshape(
            3, 3
        )
        if abs(towel[0]) < 0.047 and abs(towel[1]) < 0.026:
            other = self.towel
            z = 0.003
            pan = -3
        elif abs(local[0]) < 0.103 and abs(local[1]) < 0.054:
            other = tray
            r2 = ((self.wells[:, :2] - local[:2]) ** 2).sum(1)
            j = r2.argmin()
            if r2[j] < 0.00825**2:
                pan = j
            z = (6.5 if pan >= 0 else 5.5) * M
        else:
            other = self.paper
            local = (tips[COUNT // 2] - d.xpos[other]) @ d.xmat[other].reshape(3, 3)
            if abs(local[0]) < SIZE[0] * M / 2 and abs(local[1]) < SIZE[1] * M / 2:
                pan = -1
                z = SIZE[2] * M / 2
            else:
                other = 0
                z = 0.0
        frame = d.xmat[other].reshape(3, 3)
        n = frame[:, 2]
        depth = z - (tips - d.xpos[other]) @ n
        if pan >= 0:
            relative = (tips - d.xpos[other]) @ frame[:, :2] - self.wells[pan, :2]
            depth -= 0.001 * ((relative**2).sum(1) > 0.00825**2)
        if depth.max() <= 0:
            return
        # Project the normal onto the bending plane. A tip can push, never pull.
        transverse = n - axis * (axis @ n)
        compliance = max(0.1, transverse @ n)
        depth = np.maximum(depth, 0.0)
        load = depth * self.k / compliance
        delta = depth[:, None] * transverse / compliance
        points = tips + delta
        normal = load.sum()
        p = load @ points / normal

        def velocity(body):
            return d.cvel[body, 3:] + np.cross(d.cvel[body, :3], p - d.xipos[body])

        rel = velocity(b) - velocity(other)
        tangent = rel - (rel @ n) * n
        # Wet sliding friction at the resultant contact point.
        force = normal * (n - 0.19 * tangent / np.sqrt(tangent @ tangent + 0.002**2))
        for obj, f in ((b, force), (other, -force)):
            if obj:
                d.xfrc_applied[obj, :3] = f
                d.xfrc_applied[obj, 3:] = np.cross(p - d.xipos[obj], f)
        return (
            pan,
            (points - d.xpos[other]) @ frame[:, :2],
            load,
            delta @ mat,
            tangent @ frame[:, :2],
        )
