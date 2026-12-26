#pragma once

// CUDA primitives for single-precision open strands. Supply a vector
// with +, -, scalar multiplication, dot() and sq(). No global state.
namespace strand_contact {
__device__ float clamp(float a, float b, float c) {
    return fminf(c, fmaxf(b, a));
}
__device__ float sat(float x) {
    return clamp(x, 0.f, 1.f);
}
// Coulomb disk with a unit normal and a nonnegative normal impulse.
template <class V>
__device__ V friction(V n, float depth, V u, float mu) {
    V tangent = u - n * u.dot(n);
    return n * depth - tangent * fminf(1.f, mu * depth * rsqrtf(fmaxf(tangent.sq(), 1.e-18f)));
}

// Return the closest-point difference and the two barycentric coordinates.
template <class V>
__device__ V closest(V p0, V p1, V q0, V q1, float &s, float &t) {
    V a = p1 - p0, b = q1 - q0, d = p0 - q0;
    float u = a.sq(), v = b.sq(), ab = a.dot(b), ad = a.dot(d), bd = b.dot(d);
    float k = u * v - ab * ab;
    s = k > 1.e-16f ? sat((ab * bd - v * ad) / k) : 0.f;
    t = sat((ab * s + bd) / fmaxf(v, 1.e-18f));
    s = sat((ab * t - ad) / fmaxf(u, 1.e-18f));
    return d + a * s - b * t;
}

// Call with one synchronized CUDA block per strand and one lane per
// vertex. The shared positions must be visible to the entire block.
template <class V>
__device__ void relax_tension(V *p, int n, float rest, float ratio, int sweeps) {
    const int i = threadIdx.x;
    // A few highly loaded links can remain stretched after a fixed
    // number of coupled sweeps. Resolve the residual axial tension in
    // alternating pairs, conserving each pair's centre of mass.
    const float tolerance = ratio * rest;
    for (int sweep = 0; sweep < sweeps; ++sweep) {
        if (sweep % 4 == 0) {
            bool taut = i < n - 1 && (p[i + 1] - p[i]).sq() > tolerance * tolerance;
            if (!__syncthreads_or(taut))
                break;
        }
        for (int parity = 0; parity < 2; ++parity) {
            int j = i * 2 + parity;
            if (j < n - 1) {
                V a = p[j], b0 = p[j + 1], d = b0 - a;
                if (d.sq() > tolerance * tolerance) {
                    V tension = d * (.5f * (1.f - rest * rsqrtf(d.sq())));
                    p[j] = a + tension;
                    p[j + 1] = b0 - tension;
                }
            }
            __syncthreads();
        }
    }
}
}  // namespace strand_contact
