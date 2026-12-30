// Body of the Warp native function. All 256 lanes participate in every
// barrier. One CUDA block owns a complete bag, including its three fruit.
#if defined(__CUDA_ARCH__)
struct V {
    float x, y, z;
    V operator+(V b) const { return {x+b.x, y+b.y, z+b.z}; }
    V operator-(V b) const { return {x-b.x, y-b.y, z-b.z}; }
    V operator*(float s) const { return {x*s, y*s, z*s}; }
    float dot(V b) const { return x*b.x + y*b.y + z*b.z; }
    float square() const { return dot(*this); }
    float length() const { return sqrtf(square()); }
    V limit(float bound) const { return *this * fminf(1.f, bound*rsqrtf(fmaxf(square(), 1.e-20f))); }
    V cross(V b) const { return {y*b.z-z*b.y, z*b.x-x*b.z, x*b.y-y*b.x}; }
};

// Local gradient (negative) and a symmetric positive curvature estimate
// of the backward Euler objective. No stiffness in the normal direction
// of an unstressed membrane.
struct System {
    V f;
    float xx, yy, zz, xy, xz, yz;

    void isotropic(float k) {
        xx += k;
        yy += k;
        zz += k;
    }
    void axial(V n, float k) {
        V h = n*k;
        xx += n.x*h.x;
        yy += n.y*h.y;
        zz += n.z*h.z;
        xy += n.x*h.y;
        xz += n.x*h.z;
        yz += n.y*h.z;
    }
    V solve() const {
        // LDL^T. Inertia makes the normal block strictly positive.
        float b = xy/xx, c = xz/xx;
        float d = fmaxf(yy-b*xy, 1.e-5f);
        float e = yz-b*xz, g = e/d;
        float z = fmaxf(zz-c*xz-g*e, 1.e-5f);
        float v = f.y - b*f.x;
        float w = (f.z-c*f.x-g*v)/z;
        float y = v/d - g*w;
        return {f.x/xx-b*y-c*w, y, w};
    }
    // Unilateral penalty contact with an incremental Coulomb disk.
    // For an edge midpoint, each end receives half of the reaction.
    void contact(V n, float depth, V shift, float k, float mu, float share) {
        V tangent = shift - n*shift.dot(n);
        float kt = k*fminf(1.f, mu*depth*rsqrtf(fmaxf(tangent.square(), 1.e-20f)));
        f = f + (n*(k*depth) - tangent*kt)*share;
        isotropic(kt*share);
        axial(n, (k-kt)*share);
    }
};

constexpr int B = 256;
const int i = threadIdx.x, base = world*B;
const int nf = mat.count;
const bool sheet = i < nf, fruit = i >= nf && i < nf+3;
const int pad = i == mat.pin0 ? 0 : (i == mat.pin1 ? 1 : -1);
const int grip = 2*world + max(0, pad);
const int slot = world*8 + max(0, pad)*4;
const float* u = command.data + slot;
const float h = mat.h, m = mat.mass.data[i], inertia = m/(h*h);
const float step_damp = expf(-mat.damping*h);
const float radii[3] = {mat.r0, mat.r1, mat.r2};
V* positions = (V*)state.q.data + base;
V* velocities = (V*)state.v.data + base;
V* jaws = (V*)state.jaw.data;
V* slip = (V*)state.slip.data;
V last = positions[i], v = velocities[i];
float prev_vz = state.prev_vz.data[base+i];
V jaw = jaws[grip], offset = slip[grip];
V drive = {u[0]*mat.sx, u[1]*mat.sy, u[2]*mat.sz};
const float cap = (1.f+u[3])*0.5f*mat.normal*mat.pad_mu;
bool lost = state.released.data[grip] || !(cap > 0.f);
float demand = 0.f, strain = 0.f;
V links[8];
#pragma unroll
for (int j=0; j<8; ++j) links[j] = ((V*)mat.adj.data)[j*B+i];

__shared__ V old[B], p[B];
__shared__ float4 load[3][B];
__shared__ float4 total[3];
__shared__ float max_extension[B];
for (int step=0; step<mat.steps; ++step) {
    old[i] = last;
    __syncthreads();
    // Normal air drag using a local tangent frame and lumped reference area.
    if (sheet) {
        V a = old[(int)(links[0].x)] - last;
        V normal = {};
        #pragma unroll
        for (int j=1; j<4; ++j) {
            V candidate = a.cross(old[(int)(links[j].x)] - last);
            if (links[j].z > 0.f && candidate.square() > normal.square()) normal = candidate;
        }
        normal = normal * rsqrtf(fmaxf(normal.square(), 1.e-20f));
        float vn = v.dot(normal);
        v = v - normal * (vn * fminf(1.f, mat.drag*h*fabsf(vn)));
    }
    V predicted = last + v*h;
    if (sheet || fruit) predicted.z -= 9.81f*h*h;
    // Use only supported gravity in the initial guess, as in AdaptiveVBD.
    // The objective above always contains the full gravitational impulse.
    V current = last + v*h;
    if (sheet || fruit) current.z += h*fminf(0.f, fmaxf(-9.81f*h, v.z-prev_vz));
    prev_vz = v.z;
    if (pad >= 0) {
        jaw = jaw + drive*h;
        jaw.x = fminf(.52f, fmaxf(-.52f, jaw.x));
        jaw.y = fminf(.22f, fmaxf(-.22f, jaw.y));
        jaw.z = fminf(.57f, fmaxf(.21f, jaw.z));
        if (!lost) current = jaw + offset;
    }
    p[i] = current;
    __syncthreads();
    for (int iter=0; iter<mat.iterations; ++iter) {
        System sys = {};
        sys.f = (predicted-current)*inertia;
        sys.isotropic(inertia);
        if (sheet) {
            // Linearized hinge bending and damping. The chart stiffness
            // rows, shared by every world, include the seam hinges.
            for (int j=0; j<mat.bend.shape[0]; ++j) {
                float2 term = ((float2*)mat.bend.data)[j*B+i];
                int b = (int)term.x;
                if (term.y == 0.f) break;
                float ke = mat.bend_ke*term.y, kd = (mat.bend_kd/h)*term.y;
                sys.f = sys.f - (p[b]-old[b])*kd - p[b]*ke;
                if (b == i) sys.isotropic(ke+kd);
            }
            #pragma unroll
            for (int j=0; j<8; ++j) {
                int other = (int)(links[j].x);
                V d = p[other] - current;
                float length = sqrtf(fmaxf(d.square(), 1.e-16f));
                V n = d*(1.f/length);
                float dl = length-links[j].y;
                float k = links[j].z*mat.ke*(dl < 0.f ? mat.compression : 1.f);
                float kd = links[j].z*mat.kd/h;
                float geometric = k*fmaxf(0.f, dl)/length;
                sys.f = sys.f + n*(k*dl + kd*(length-(old[other]-last).length()));
                sys.isotropic(geometric);
                sys.axial(n, k+kd-geometric);
                if (iter == mat.iterations-1 && links[j].z > 0.f)
                    strain = fmaxf(strain, dl/links[j].y);
            }
        }
        // Obstacles are freely translating oblate fruit. Sample vertices
        // and all edge midpoints, including both cell diagonals. The same
        // forces with opposite sign enter the center solves below.
        for (int f=0; f<3; ++f) {
            V center = p[nf+f];
            V d = current - center;
            System hit = {};
            float curvature = 0.f;
            if (sheet && d.square() < .0049f) {
                V dv = center - old[nf+f];
                for (int j=-1; j<8; ++j) {
                    V r = d, move = current-last-dv;
                    float share = 1.f;
                    if (j >= 0) {
                        V entry = links[j];
                        if (entry.z == 0.f) break;
                        int b = (int)(entry.x);
                        r = (current+p[b])*.5f-center;
                        move = (current-last+p[b]-old[b])*.5f-dv;
                        share = .5f;
                    }
                    r.z /= .94f;
                    float radius = radii[f]+mat.gap;
                    if (r.square() < radius*radius) {
                        float depth = radius-r.length();
                        r.z /= .94f;
                        V n = r*rsqrtf(fmaxf(r.square(), 1.e-16f));
                        float k = mat.contact*.35f;
                        hit.contact(n, depth, move, k, mat.mu, share);
                        curvature += k*share;
                    }
                }
            }
            sys.f = sys.f + hit.f;
            sys.xx += hit.xx;
            sys.yy += hit.yy;
            sys.zz += hit.zz;
            sys.xy += hit.xy;
            sys.xz += hit.xz;
            sys.yz += hit.yz;
            load[f][i] = make_float4(-hit.f.x, -hit.f.y, -hit.f.z, curvature);
        }
        __syncthreads();
        // Fixed reduction order avoids scheduling-dependent slip decisions.
        if (i < 96) {
            int f = i/32, lane = i%32;
            float4 sum = {};
            #pragma unroll
            for (int j=lane; j<B; j+=32) {
                float4 a = load[f][j];
                sum.x += a.x; sum.y += a.y; sum.z += a.z; sum.w += a.w;
            }
            for (int j=16; j>0; j/=2) {
                sum.x += __shfl_down_sync(0xffffffff, sum.x, j);
                sum.y += __shfl_down_sync(0xffffffff, sum.y, j);
                sum.z += __shfl_down_sync(0xffffffff, sum.z, j);
                sum.w += __shfl_down_sync(0xffffffff, sum.w, j);
            }
            if (!lane) total[f] = sum;
        }
        __syncthreads();
        if (fruit) {
            int id = i-nf;
            float4 a = total[id];
            sys.f = sys.f + V{a.x,a.y,a.z};
            sys.isotropic(a.w);
            for (int f=0; f<3; ++f) {
                if (id == f) continue;
                V d = current - p[nf+f];
                d.z /= .94f;
                float depth = radii[id]+radii[f]-d.length();
                if (depth > 0.f) {
                    d.z /= .94f;
                    V n = d*rsqrtf(fmaxf(d.square(), 1.e-16f));
                    sys.contact(n, depth, current-last-p[nf+f]+old[nf+f], mat.contact, mat.mu, 1.f);
                }
            }
        }
        if (sheet || fruit) {
            float floor = sheet ? mat.floor : radii[i-nf]*.94f;
            if (current.z < floor)
                sys.contact({0.f,0.f,1.f}, floor-current.z, current-last, mat.contact, mat.mu, 1.f);
            V delta;
            if (pad >= 0 && !lost) {
                // Return the trial tangential traction to the pad Coulomb
                // disk. The crown can slide parallel to the rubber face.
                V e = current - jaw - offset;
                V trial = {sys.f.x+sys.xx*e.x+sys.xz*e.z, 0.f, sys.f.z+sys.xz*e.x+sys.zz*e.z};
                demand = trial.length();
                V excess = trial - trial.limit(cap);
                float det = fmaxf(1.e-8f, sys.xx*sys.zz-sys.xz*sys.xz);
                delta = V{sys.zz*excess.x-sys.xz*excess.z, 0.f, sys.xx*excess.z-sys.xz*excess.x}*(1.f/det) - e;
            } else {
                delta = sys.solve();
            }
            current = current + delta.limit(.005f)*.62f;
            current.z = fmaxf(current.z, floor-.00025f);
        }
        __syncthreads();
        p[i] = current;
        __syncthreads();
    }
    if (pad >= 0 && !lost) {
        offset = current - jaw;
        if (fabsf(offset.x) > .018f || fabsf(offset.z) > .0045f) lost = true;
    }
    v = (current-last)*(step_damp/h);
    last = current;
    __syncthreads();
}
state.prev_vz.data[base+i] = prev_vz;
positions[i] = last;
velocities[i] = v;
if (pad >= 0) {
    ((V*)state.drive.data)[grip] = (jaw-jaws[grip])*(1.f/(h*mat.steps));
    jaws[grip] = jaw;
    slip[grip] = offset;
    state.released.data[grip] = lost;
    state.demand.data[grip] = lost ? 0.f : demand;
}
max_extension[i] = (isfinite(last.square()) && isfinite(v.square())) ? strain : 1.e6f;
__syncthreads();
for (int j=B/2; j>0; j/=2) {
    if (i < j) max_extension[i] = fmaxf(max_extension[i], max_extension[i+j]);
    __syncthreads();
}
if (!i) state.strain.data[world] = max_extension[0];
__syncthreads();
max_extension[i] = sheet ? last.z : 1.e6f;
__syncthreads();
for (int j=B/2; j>0; j/=2) {
    if (i < j) max_extension[i] = fminf(max_extension[i], max_extension[i+j]);
    __syncthreads();
}
if (!i) state.bottom.data[world] = max_extension[0];
#endif
