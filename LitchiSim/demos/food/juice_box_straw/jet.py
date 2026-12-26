"""Litchi slender jet with explicit measured packet volumes. Flat collector is the bench."""

import json

import numpy as np
import warp as wp

from litchisim.engine.backend.custom import slender_jet as jet


@wp.kernel
def advance_source(
    j: jet.Jet, index: int, volume: wp.float64, origin: wp.vec3, speed: wp.vec3
):
    jet.emit(j, 0, index, 0, volume, origin, speed)


def integrate(name, folder):
    root = folder
    q = np.load(root / (name + "-flow.npy"))
    fn = root / (name + ".npz")
    d = dict(np.load(fn))
    H = round(1.0 / q[1, 0])
    N = 220
    out = np.zeros((len(d["t"]), N, 5))
    jet0 = jet.allocate(
        1,
        N,
        "cpu",
        receiver=0,
        mouth=-0.60,
        aperture=0.1,
        bottom=-0.65,
        radius=0.2,
        floor=0.002,
    )
    xyz = wp.zeros((1, 1), dtype=wp.vec3, device="cpu")
    mat = wp.array(
        np.eye(3, dtype=np.float32)[None, None], dtype=wp.mat33, device="cpu"
    )
    lev = wp.zeros(1, dtype=float, device="cpu")
    hz = 500
    skip = H // hz
    vols = np.zeros(N)
    shot = np.zeros(N)
    pools = []
    dst = []
    n = 0
    balance = 0.0
    for t in range(len(d["t"])):
        tick = t * 20
        for k in range(max(1, tick - 19), tick + 1):
            a = q[(k - 1) * skip + 1 : k * skip + 1]
            vol = float(a[:, 3].sum())
            if vol > 0:
                origin = a[-1, 5:8]
                vel = a[-1, 8:11] * a[-1, 2]
                wp.launch(
                    advance_source,
                    1,
                    inputs=[jet0, k, wp.float64(vol), wp.vec3(*origin), wp.vec3(*vel)],
                    device="cpu",
                )
                shot[k % N] = k
                vols[k % N] = vol
            if vols.sum() > 0.0:
                wp.launch(
                    jet.advect,
                    (1, N),
                    inputs=[jet0, 1.0 / hz, xyz, mat, lev],
                    device="cpu",
                )
                hit = (vols > 0) & (jet0.amount.numpy()[0] == 0)
                if hit.any():
                    for j in np.where(hit)[0]:
                        a1 = jet0.position.numpy()[0, j]
                        pools.append([a1[0], a1[1], vols[j], t])
                    vols[hit] = 0.0
        if jet0.overflow.numpy()[0]:
            raise RuntimeError("loss")
        balance = max(
            balance, abs(d["juice"][t] - (vols.sum() + jet0.lost.numpy()[0]) * 1e6)
        )
        ids = np.where(vols > 0.0)[0]
        ids = ids[np.argsort(-shot[ids])]
        n = len(ids)
        out[t, :n, :3] = jet0.position.numpy()[0, ids]
        out[t, :n, 3] = vols[ids]
        out[t, :n, 4] = shot[ids]
        dst.append(len(pools))
    assert balance < 1.0e-6
    d.update(flight=out, pool=np.array(pools).reshape(-1, 4), settled=np.array(dst))
    np.savez_compressed(fn, **d)
    p = root / (name + ".json")
    r = json.loads(p.read_text())
    r.update(jet_balance_error_ml=balance, landed_ml=float(jet0.lost.numpy()[0] * 1e6))
    p.write_text(json.dumps(r, indent=2))
