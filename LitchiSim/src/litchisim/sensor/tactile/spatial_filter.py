"""CUDA-graph friendly separable compliance filter for frozen sensor parameters."""
import warp as wp


@wp.kernel
def cache_taps(
    sigma: wp.array(dtype=float), pixels_per_m: wp.array(dtype=float),
    taps: wp.array2d(dtype=float),
):
    sensor, offset = wp.tid()
    value = float(1.0)
    if offset > 0:
        value = float(0.0)
        if sigma[sensor] > 0.0:
            x = float(offset) / (sigma[sensor] * pixels_per_m[sensor])
            value = wp.exp(-0.5 * x * x)
    taps[sensor, offset] = value


@wp.kernel
def gather_axis(
    pressure: wp.array(dtype=float), shear: wp.array(dtype=wp.vec3),
    source_weight: wp.array(dtype=float), area: wp.array(dtype=float),
    valid: wp.array(dtype=int), taps: wp.array2d(dtype=float),
    radii: wp.array(dtype=int), width: int, height: int, horizontal: bool,
    out_pressure: wp.array(dtype=float), out_shear: wp.array(dtype=wp.vec3),
    out_weight: wp.array(dtype=float),
):
    dest = wp.tid()
    sensor = dest // (width * height)
    p = float(0.0)
    s = wp.vec3(0.0)
    w = float(0.0)
    if valid[dest] != 0:
        coord = (dest // width) % height
        stride = width
        length = height
        if horizontal:
            coord = dest % width
            stride = 1
            length = width
        radius = radii[sensor]
        for offset in range(wp.max(-radius, -coord), wp.min(radius, length - 1 - coord) + 1):
            src = dest + offset * stride
            if valid[src] != 0:
                weight = taps[sensor, wp.abs(offset)]
                p += weight * pressure[src]
                if horizontal:
                    s += weight * shear[src] / area[src]
                    w += weight
                else:
                    s += weight * shear[src]
                    w += weight * source_weight[src]
    out_pressure[dest] = p
    out_shear[dest] = s
    out_weight[dest] = w
