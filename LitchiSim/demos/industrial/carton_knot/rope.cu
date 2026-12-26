// One open strand and one free carton per block. Coordinates use SI units.
struct V {
    float x, y, z;
    __device__ V operator+(V a) const { return {x + a.x, y + a.y, z + a.z}; }
    __device__ V operator-(V a) const { return {x - a.x, y - a.y, z - a.z}; }
    __device__ V operator*(float c) const { return {x * c, y * c, z * c}; }
    __device__ float dot(V a) const { return x * a.x + y * a.y + z * a.z; }
    __device__ float sq() const { return dot(*this); }
    __device__ float len() const { return sqrtf(sq()); }
    __device__ V unit() const { return *this * rsqrtf(fmaxf(sq(), 1.e-18f)); }
    __device__ V cross(V a) const {
        return {y * a.z - z * a.y, z * a.x - x * a.z, x * a.y - y * a.x};
    }
    __device__ V mul(V a) const { return {x * a.x, y * a.y, z * a.z}; }
};
// Fixed point reductions keep contact ordering out of the trajectory.
struct Sum {
    int x, y, z;
    __device__ void add(V a) {
        atomicAdd(&x, __float2int_rn(a.x * 4294967296.f));
        atomicAdd(&y, __float2int_rn(a.y * 4294967296.f));
        atomicAdd(&z, __float2int_rn(a.z * 4294967296.f));
    }
    __device__ V get() const { return V{float(x), float(y), float(z)} * (1.f / 4294967296.f); }
};
#include "strand_contact.cuh"
using strand_contact::friction;
using strand_contact::sat;

struct Carton {
    V p, x, y, z, v, w;
    __device__ V local(V a) const { return {x.dot(a), y.dot(a), z.dot(a)}; }
    __device__ V world(V a) const { return x * a.x + y * a.y + z * a.z; }
};
struct Pair {
    int a, b;
    float s, t;
    V n;
};
constexpr int N = 128;
constexpr float H = .0005f, MASS = .00042f;
constexpr float X = .226f, Y = .302f, Z = .059f;
constexpr float TABLE = .025f;
constexpr float R = .0040f;
__device__ bool near_pair(V *p, int i, int j, Pair &c) {
    if ((p[i] - p[j]).sq() > .0025f)
        return false;
    float s, t;
    V gap = strand_contact::closest(p[i], p[i + 1], p[j], p[j + 1], s, t);
    if (gap.sq() > (2 * R + .0025f) * (2 * R + .0025f))
        return false;
    c = {i, j, s, t, gap.unit()};
    return true;
}
// Each projected point advances along the nearest face, edge or corner.
__device__ float box_normal(V a, V &n) {
    constexpr float bevel = .005f;
    V u = {fabsf(a.x) - (X - bevel), fabsf(a.y) - (Y - bevel), fabsf(a.z) - (Z - bevel)};
    V d = {copysignf(fmaxf(0.f, u.x), a.x), copysignf(fmaxf(0.f, u.y), a.y),
           copysignf(fmaxf(0.f, u.z), a.z)};
    if (d.sq() > 1.e-16f) {
        n = d.unit();
        return d.len() - bevel;
    }
    if (u.x > u.y && u.x > u.z) {
        n = {copysignf(1.f, a.x), 0, 0};
        return u.x - bevel;
    }
    if (u.y > u.z) {
        n = {0, copysignf(1.f, a.y), 0};
        return u.y - bevel;
    }
    n = {0, 0, copysignf(1.f, a.z)};
    return u.z - bevel;
}
extern "C" __global__ void advance(V *pos, V *vel, Carton *cart, const float *material,
                                   const V *grip, float *info, float4 *memory, int substeps) {
    int e = blockIdx.x, i = threadIdx.x;
    __shared__ V p[N], prev[N];
    __shared__ Sum dx[N], impulse, angular;
    __shared__ Pair pairs[256];
    __shared__ int count;
    __shared__ Carton b;
    int g = e * N + i;
    material += e * 4;
    info += e * 32;
    float rest = material[0], mu = material[1], m = material[2], surface = material[3];
    V inertia = {3.f / (m * (Y * Y + Z * Z)), 3.f / (m * (X * X + Z * Z)),
                 3.f / (m * (X * X + Y * Y))};
    if (i == 0)
        b = cart[e];
    memory += 256 * e;
    V q = pos[g], v = vel[g];
    if (i < 6 || i == 12 || i == 13)
        info[i] = 0.f;
    for (int it = 0; it < substeps; it++) {
        if (i == 0) {
            impulse = {};
            angular = {};
            count = 0;
            b.v.z -= 9.81f * H;
        }
        prev[i] = q;
        dx[i] = {};
        __syncthreads();
        V acc = {0, 0, -9.81f};
        v = v * .9988f + acc * H;
        V pred = q + v * H;
        if (i > 0 && i < N - 1) {
            V bend = prev[i - 1] + prev[i + 1] - q * 2;
            V lap = bend * 2;
            if (i > 1)
                lap = lap - (prev[i - 2] + q - prev[i - 1] * 2);
            if (i < N - 2)
                lap = lap - (prev[i + 2] + q - prev[i + 1] * 2);
            pred = pred + lap * .0038f;
        }
        p[i] = pred;
        __syncthreads();
        if (i < N - 3) {
            for (int j = i + 3; j < N - 1; j++) {
                Pair pair;
                if (near_pair(p, i, j, pair)) {
                    int id = atomicAdd(&count, 1);
                    if (id < 256)
                        pairs[id] = pair;
                }
            }
        }
        // Resolve a finite sensor patch per pad. No node is tagged for grasping.
        // Only compressive contact can supply tangential traction.
        V center = {}, axis = {}, delta = {};
        float half_width = 0.f, compression = 0.f;
        int hand = -1;
        for (int h = 0; h < 2; h++) {
            const V *finger = grip + 8 * e + 2 * h;
            V t0 = finger[0], t1 = finger[1], dv0 = finger[4] - t0, dv1 = finger[5] - t1;
            V a = t0 + dv0 * (float(it + 1) / substeps), c = t1 + dv1 * (float(it + 1) / substeps);
            V mid = (a + c) * .5f, off = pred - mid;
            if (off.sq() > .00018f)
                continue;
            V ax = (c - a).unit();
            float width = .5f * (c - a).len(), dist = off.dot(ax);
            V tangent = off - ax * dist;
            if (tangent.sq() < .000064f && fabsf(dist) < width + .002f && width < R + .0018f) {
                hand = h;
                axis = ax;
                center = mid;
                half_width = width;
                delta = (dv0 + dv1) * (.5f / substeps);
            }
        }
        // Near the material's elastic limit, kinetic friction replaces
        // static friction on a loaded fold of the cardboard.
        float longest = 0.f;
        if (i > 0)
            longest = (prev[i - 1] - q).len();
        if (i < N - 1)
            longest = fmaxf(longest, (prev[i + 1] - q).len());
        float sliding = 1.f - .74f * sat((longest / rest - 1.035f) / .02f);
        float traction = surface * sliding;
        V arm = pred - b.p;
        V curve = b.v + b.w.cross(arm);
        V normal;
        float gap = box_normal(b.local(arm - curve * H), normal) - R;
        normal = b.world(normal);
        V box_delta = {}, reaction = {};
        __syncthreads();
        int total = min(count, 256);
        // Transport elastic micro-slip only across consecutive contacts
        // of the same two material segments. Each bristle has a return
        // mapping at the Coulomb bound. Opening the gap erases it.
        V history[2] = {};
        float pressure[2] = {};
        for (int j = i; j < total; j += N) {
            Pair c = pairs[j];
            for (int a = 0; a < int(info[8]) && a < 256; a++) {
                float4 state = memory[a];
                if (int(state.w) == 1 + c.a * N + c.b) {
                    history[j / N] = {state.x, state.y, state.z};
                    break;
                }
            }
        }
        __syncthreads();
        for (int k = 0; k < 20; k++) {
            // Red/black axial constraints. The ends are unconstrained.
            if (i < 64) {
                V a = p[i * 2], b0 = p[i * 2 + 1], d = b0 - a;
                V push = d * (.69f * (1.f - rest * rsqrtf(fmaxf(d.sq(), 1.e-15f))));
                p[i * 2] = a + push;
                p[i * 2 + 1] = b0 - push;
            }
            __syncthreads();
            if (i < 63) {
                int j = i * 2 + 1;
                V a = p[j], b0 = p[j + 1], d = b0 - a;
                V push = d * (.69f * (1.f - rest * rsqrtf(fmaxf(d.sq(), 1.e-15f))));
                p[j] = a + push;
                p[j + 1] = b0 - push;
            }
            __syncthreads();
            for (int j = i; j < total; j += N) {
                Pair c = pairs[j];
                int a = c.a, z = c.b;
                float s = c.s, t = c.t;
                V gap_now = p[a] * (1 - s) + p[a + 1] * s - p[z] * (1 - t) - p[z + 1] * t;
                float depth = 2.f * R - c.n.dot(gap_now);
                if (depth > 0.f) {
                    V last =
                        prev[a] * (1 - s) + prev[a + 1] * s - prev[z] * (1 - t) - prev[z + 1] * t;
                    V push = friction(c.n, depth, gap_now - last + history[j / N], mu) *
                             (.56f / (2.f * (1.f + s * (s - 1.f) + t * (t - 1.f))));
                    pressure[j / N] += depth;
                    dx[a].add(push * (1 - s));
                    dx[a + 1].add(push * s);
                    dx[z].add(push * (t - 1));
                    dx[z + 1].add(push * (-t));
                }
            }
            __syncthreads();
            V a = p[i] + dx[i].get();
            dx[i] = {};
            float depth = -gap - (a - pred).dot(normal);
            if (depth > 0.f) {
                V push = friction(normal, depth, a - q - curve * H, traction);
                a = a + push;
                box_delta = box_delta - push;
            }
            float base = fabsf(a.y) > .14f ? TABLE : 0.f;
            if (a.z < base + R) {
                a = a + friction({0, 0, 1}, base + R - a.z, a - q, .36f);
            }
            if (hand >= 0) {
                // Implicit opposing normal springs and a two-dimensional
                // static/sliding friction disk, accumulated over iterations.
                constexpr float K = 6700.f * H * H / MASS;
                V raw = a + reaction;
                float h = (raw - center).dot(axis);
                float x = R - half_width, y = h / (1 + 2 * K);
                if (fabsf(y) > x)
                    y = copysignf(fmaxf(0.f, (fabsf(h) + K * x) / (1 + K)), h);
                if (x < 0.f && fabsf(h) < -x)
                    y = h;
                float f0 = K * fmaxf(x - y, 0.f), f1 = K * fmaxf(x + y, 0.f);
                compression = fminf(f0, f1);
                V push = friction(axis, f0 + f1, raw - q - delta, 1.3f) - axis * (2.f * f1);
                reaction = push * (-1);
                a = raw + push;
            }
            p[i] = a;
            __syncthreads();
        }
        // Revisit only stretched links. Keep the contact, strain and
        // hand-load diagnostics on the resulting physical positions.
        strand_contact::relax_tension(p, N, rest, 1.04f, 32);
        for (int j = i; j < total; j += N) {
            Pair c = pairs[j];
            int a = c.a, z = c.b;
            V sep = p[a] * (1 - c.s) + p[a + 1] * c.s - p[z] * (1 - c.t) - p[z + 1] * c.t;
            V last =
                prev[a] * (1 - c.s) + prev[a + 1] * c.s - prev[z] * (1 - c.t) - prev[z + 1] * c.t;
            V drift = sep - last + history[j / N];
            drift = drift - c.n * drift.dot(c.n);
            float limit = fminf(.00035f, mu * pressure[j / N] * .16f);
            V elastic = drift * fminf(1.f, limit * rsqrtf(fmaxf(1.e-18f, drift.sq())));
            memory[j] = {elastic.x, elastic.y, elastic.z, float(1 + a * N + z)};
            if (z - a > N / 2) {
                atomicMax((int *)(info + 10), __float_as_int(fmaxf(0, 2.f * R - c.n.dot(sep))));
            }
        }
        if (i < N - 1) {
            float strain = (p[i + 1] - p[i]).len() / rest - 1.f;
            atomicMax((int *)(info + 11), __float_as_int(fmaxf(0, strain)));
        }
        if (!isfinite(q.sq()))
            atomicExch((int *)(info + 9), __float_as_int(2.f));
        if (box_delta.sq() > 0.f) {
            impulse.add(box_delta);
            angular.add(arm.cross(box_delta));
        }
        if (hand >= 0) {
            float scale = MASS / (H * H * substeps);
            atomicAdd(info + 3 * hand, reaction.x * scale);
            atomicAdd(info + 3 * hand + 1, reaction.y * scale);
            atomicAdd(info + 3 * hand + 2, reaction.z * scale);
            atomicAdd(info + 12 + hand, compression * scale);
        }
        v = (p[i] - q) * (1.f / H);
        q = p[i];
        __syncthreads();
        if (i == 0) {
            b.v = b.v + impulse.get() * (MASS / (m * H));
            b.w = b.w + b.world(inertia.mul(b.local(angular.get()))) * (MASS / H);
            float table = 0;
            // Non-adhesive contact on two runners that leave the underside open.
            // Intersections of the four lower edges with the runner lips.
            // A corner can descend into the slot while its edge still bears load.
            V extra[8];
            int contacts = 4;
            if (b.p.z - Z - X * fabsf(b.x.z) - Y * fabsf(b.y.z) < TABLE + .005f) {
                for (int edge = 0; edge < 4; ++edge) {
                    V center = b.world({edge < 2 ? (edge ? X : -X) : 0.f,
                                        edge >= 2 ? (edge == 2 ? Y : -Y) : 0.f, -Z});
                    V axis = edge < 2 ? b.y * Y : b.x * X;
                    if (fabsf(axis.y) < 1.e-7f)
                        continue;
                    for (int dir = -1; dir <= 1; dir += 2) {
                        float u = (.14f * dir - b.p.y - center.y) / axis.y;
                        if (fabsf(u) < 1.f) {
                            V r = center + axis * u;
                            if (fabsf(b.p.y + center.y + axis.y) < .14f ||
                                fabsf(b.p.y + center.y - axis.y) < .14f)
                                extra[contacts++ - 4] = r;
                        }
                    }
                }
            }
            for (int r = 0; r < 4; r++)
                for (int j = 0; j < contacts; j++) {
                    int h = (r % 2 == 0) ? j : contacts - 1 - j;
                    V u = h < 4 ? b.world({h & 1 ? X : -X, h & 2 ? Y : -Y, -Z}) : extra[h - 4];
                    float z = b.p.z + u.z;
                    V vel0 = b.v + b.w.cross(u);
                    float base = h >= 4 || fabsf(b.p.y + u.y) > .14f ? TABLE : 0.f;
                    float vn = (base - z) / H - vel0.z;
                    if (vn > 0.f) {
                        V t = u.cross({0, 0, 1});
                        float fn = vn / (1.f / m + t.dot(b.world(inertia.mul(b.local(t)))));
                        V hit = friction({0, 0, 1}, fn, vel0 * (.25f * m), .64f);
                        b.v = b.v + hit * (1.f / m);
                        b.w = b.w + b.world(inertia.mul(b.local(u.cross(hit))));
                        table += fn;
                    }
                }
            b.p = b.p + b.v * H;
            b.x = (b.x + b.w.cross(b.x) * H).unit();
            b.y = b.y + b.w.cross(b.y) * H;
            b.z = b.x.cross(b.y).unit();
            b.y = b.z.cross(b.x);
            b.w = b.w * .999f;
            info[6] = table / H;
            info[7] = impulse.get().z * (MASS / (H * H));
            info[8] = float(count);
            if (count > 256)
                info[9] = 1.f;
        }
        __syncthreads();
    }
    pos[g] = q;
    vel[g] = v;
    if (i == 0)
        cart[e] = b;
}