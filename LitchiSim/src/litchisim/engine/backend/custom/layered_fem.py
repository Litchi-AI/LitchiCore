"""Experimental implicit corotational tetra FEM with thickness-face CZM.

Bulk deformation uses 3D strain and Lame coefficients. A four-point integral
on every side face resolves opening at different depths, including bending.
Nodes, forces, constitutive histories, PCG and line search stay on the device.
Double precision avoids coordinate-quantization forces at stiff interfaces;
consumer-GPU throughput is consequently an explicit prototype tradeoff.
Sampled closed-boundary contact and translation sweep guards are optional.
Exact rotating edge/edge CCD is not provided.
"""
import functools
import math
import numpy as np
import warp as wp
from .device import cuda_device
from .layered_contact import inside
from .layered_environment import geometry as static_geometry
from .layered_fem_mesh import RindLayer, layered_columns

@wp.func
def _identity():
    return wp.mat33d(wp.float64(1.0), wp.float64(0.0), wp.float64(0.0), wp.float64(0.0), wp.float64(1.0), wp.float64(0.0), wp.float64(0.0), wp.float64(0.0), wp.float64(1.0))

@wp.func
def _elastic(F: wp.mat33d, mu: wp.float64, lam: wp.float64):
    R = F
    if wp.determinant(F) > wp.float64(0.001):
        for iteration in range(8):
            R = wp.float64(0.5) * (R + wp.transpose(wp.inverse(R)))
    else:
        R = _identity()
    local = wp.transpose(R) * F
    strain = wp.float64(0.5) * (local + wp.transpose(local)) - _identity()
    tr = wp.trace(strain)
    stress = R * (wp.float64(2.0) * mu * strain + lam * tr * _identity())
    energy = mu * wp.ddot(strain, strain) + wp.float64(0.5) * lam * tr * tr
    return (R, stress, energy)

@wp.func
def _deformation(e: int, q: wp.array[wp.vec3d], rest: wp.array[wp.vec3d], tet: wp.array[wp.vec4i], grad: wp.array[wp.vec3d]):
    ids = tet[e]
    F = _identity()
    for k in range(4):
        F = F + wp.outer(q[ids[k]] - rest[ids[k]], grad[4 * e + k])
    return F

@wp.kernel
def _begin(q: wp.array[wp.vec3d], v: wp.array[wp.vec3d], old: wp.array[wp.vec3d], pred: wp.array[wp.vec3d], fixed: wp.array[int], target: wp.array[wp.vec3d], dt: wp.float64, damping: wp.float64):
    i = wp.tid()
    old[i] = q[i]
    pred[i] = q[i] + dt * wp.exp(-damping * dt) * v[i]
    if fixed[i] != 0:
        q[i] = target[i]

@wp.kernel
def _bulk(q: wp.array[wp.vec3d], rest: wp.array[wp.vec3d], tet: wp.array[wp.vec4i], grad: wp.array[wp.vec3d], mu: wp.array[wp.float64], lam: wp.array[wp.float64], rotation: wp.array[wp.mat33d], stress: wp.array[wp.mat33d], jac: wp.array[wp.float64]):
    e = wp.tid()
    F = _deformation(e, q, rest, tet, grad)
    R, P, energy = _elastic(F, mu[e], lam[e])
    rotation[e] = R
    stress[e] = P
    jac[e] = wp.determinant(F)

@wp.kernel
def _bulk_action(u: wp.array[wp.vec3d], tet: wp.array[wp.vec4i], grad: wp.array[wp.vec3d], mu: wp.array[wp.float64], lam: wp.array[wp.float64], rotation: wp.array[wp.mat33d], stress: wp.array[wp.mat33d], state: wp.array[wp.float64]):
    if state[7] == wp.float64(0.0):
        return
    e = wp.tid()
    ids = tet[e]
    R = rotation[e]
    G = wp.mat33d(wp.float64(0.0))
    for k in range(4):
        G = G + wp.outer(wp.transpose(R) * u[ids[k]], grad[4 * e + k])
    stress[e] = R * (mu[e] * (G + wp.transpose(G)) + lam[e] * wp.trace(G) * _identity())

@wp.kernel
def _cohesive(q: wp.array[wp.vec3d], ids: wp.array[int], weights: wp.array[wp.vec4d], area: wp.array[wp.float64], stiffness: wp.array[wp.float64], damage: wp.array[wp.float64], delta: wp.array[wp.vec3d], coefficient: wp.array[wp.float64]):
    k = wp.tid()
    d = wp.vec3d(wp.float64(0.0))
    for j in range(4):
        d = d + weights[k][j] * (q[ids[8 * k + 4 + j]] - q[ids[8 * k + j]])
    delta[k] = d
    coefficient[k] = stiffness[k] * area[k] * wp.max(wp.float64(1.0) - damage[k], wp.float64(0.0))

@wp.kernel
def _cohesive_action(u: wp.array[wp.vec3d], ids: wp.array[int], weights: wp.array[wp.vec4d], delta: wp.array[wp.vec3d], state: wp.array[wp.float64]):
    if state[7] == wp.float64(0.0):
        return
    k = wp.tid()
    d = wp.vec3d(wp.float64(0.0))
    for j in range(4):
        d = d + weights[k][j] * (u[ids[8 * k + 4 + j]] - u[ids[8 * k + j]])
    delta[k] = d

@wp.kernel
def _contact(q: wp.array[wp.vec3d], ids: wp.array[wp.vec3i], weights: wp.array[wp.vec3d], area: wp.array[wp.float64], tool: wp.array[wp.vec4d], stiffness: wp.float64, normal: wp.array[wp.vec3d], force: wp.array[wp.vec3d], coefficient: wp.array[wp.float64]):
    k = wp.tid()
    v = ids[k]
    N = weights[k]
    p = N[0] * q[v[0]] + N[1] * q[v[1]] + N[2] * q[v[2]]
    sphere = tool[0]
    d = p - wp.vec3d(sphere[0], sphere[1], sphere[2])
    distance = wp.length(d)
    penetration = wp.min(distance - sphere[3], wp.float64(0.0))
    n = d / wp.max(distance, wp.float64(1e-12))
    a = wp.float64(0.0)
    if sphere[3] > wp.float64(0.0) and penetration < wp.float64(0.0):
        a = stiffness * area[k]
    normal[k] = n
    coefficient[k] = a
    force[k] = a * penetration * n

@wp.kernel
def _contact_action(u: wp.array[wp.vec3d], ids: wp.array[wp.vec3i], weights: wp.array[wp.vec3d], normal: wp.array[wp.vec3d], coefficient: wp.array[wp.float64], force: wp.array[wp.vec3d], state: wp.array[wp.float64]):
    if state[7] == wp.float64(0.0):
        return
    k = wp.tid()
    v = ids[k]
    N = weights[k]
    d = N[0] * u[v[0]] + N[1] * u[v[1]] + N[2] * u[v[2]]
    force[k] = coefficient[k] * wp.dot(normal[k], d) * normal[k]

@wp.kernel
def _residual(q: wp.array[wp.vec3d], rest: wp.array[wp.vec3d], pred: wp.array[wp.vec3d], mass: wp.array[wp.float64], external: wp.array[wp.vec3d], fixed: wp.array[int], dt: wp.float64, tet_off: wp.array[int], tet_inc: wp.array[wp.vec2i], grad: wp.array[wp.vec3d], volume: wp.array[wp.float64], mu: wp.array[wp.float64], lam: wp.array[wp.float64], rotation: wp.array[wp.mat33d], stress: wp.array[wp.mat33d], coh_off: wp.array[int], coh_inc: wp.array[wp.vec2i], coh_N: wp.array[wp.vec4d], coh_delta: wp.array[wp.vec3d], coh_k: wp.array[wp.float64], con_off: wp.array[int], con_inc: wp.array[wp.vec2i], con_N: wp.array[wp.vec3d], con_normal: wp.array[wp.vec3d], con_force: wp.array[wp.vec3d], con_k: wp.array[wp.float64], area: wp.array[wp.float64], normal: wp.array[wp.vec3d], foundation_k: wp.float64, adhesion_k: wp.float64, adhesion_damage: wp.array[wp.float64], gradient: wp.array[wp.vec3d], rhs: wp.array[wp.vec3d], inverse_diagonal: wp.array[wp.mat33d]):
    i = wp.tid()
    inertia = mass[i] / (dt * dt)
    I = _identity()
    g = inertia * (q[i] - pred[i]) - external[i]
    H = inertia * I
    for entry in range(tet_off[i], tet_off[i + 1]):
        item = tet_inc[entry]
        e = item[0]
        b = grad[4 * e + item[1]]
        rb = rotation[e] * b
        g = g + volume[e] * (stress[e] * b)
        H = H + volume[e] * (mu[e] * wp.dot(b, b) * I + (mu[e] + lam[e]) * wp.outer(rb, rb))
    for entry in range(coh_off[i], coh_off[i + 1]):
        item = coh_inc[entry]
        k = item[0]
        corner = item[1]
        s = wp.float64(-wp.float64(1.0))
        if corner >= 4:
            s = wp.float64(1.0)
        N = s * coh_N[k][corner % 4]
        g = g + N * coh_k[k] * coh_delta[k]
        H = H + N * N * coh_k[k] * I
    for entry in range(con_off[i], con_off[i + 1]):
        item = con_inc[entry]
        k = item[0]
        N = con_N[k][item[1]]
        g = g + N * con_force[k]
        H = H + N * N * con_k[k] * wp.outer(con_normal[k], con_normal[k])
    displacement = q[i] - rest[i]
    n = normal[i]
    penetration = wp.min(wp.dot(displacement, n), wp.float64(0.0))
    ka = adhesion_k * area[i] * wp.max(wp.float64(1.0) - adhesion_damage[i], wp.float64(0.0))
    g = g + ka * displacement + foundation_k * area[i] * penetration * n
    H = H + ka * I
    if penetration < wp.float64(0.0):
        H = H + foundation_k * area[i] * wp.outer(n, n)
    gradient[i] = g
    if fixed[i] != 0:
        rhs[i] = wp.vec3d(wp.float64(0.0))
        inverse_diagonal[i] = I
    else:
        rhs[i] = -g
        inverse_diagonal[i] = wp.inverse(H + wp.float64(1e-12) * I)

@wp.kernel
def _node_action(u: wp.array[wp.vec3d], q: wp.array[wp.vec3d], rest: wp.array[wp.vec3d], mass: wp.array[wp.float64], fixed: wp.array[int], dt: wp.float64, tet_off: wp.array[int], tet_inc: wp.array[wp.vec2i], grad: wp.array[wp.vec3d], volume: wp.array[wp.float64], stress: wp.array[wp.mat33d], coh_off: wp.array[int], coh_inc: wp.array[wp.vec2i], coh_N: wp.array[wp.vec4d], coh_delta: wp.array[wp.vec3d], coh_k: wp.array[wp.float64], con_off: wp.array[int], con_inc: wp.array[wp.vec2i], con_N: wp.array[wp.vec3d], con_force: wp.array[wp.vec3d], area: wp.array[wp.float64], normal: wp.array[wp.vec3d], foundation_k: wp.float64, adhesion_k: wp.float64, adhesion_damage: wp.array[wp.float64], out: wp.array[wp.vec3d], state: wp.array[wp.float64]):
    if state[7] == wp.float64(0.0):
        return
    i = wp.tid()
    if fixed[i] != 0:
        out[i] = u[i]
        return
    value = (mass[i] / (dt * dt) + adhesion_k * area[i] * wp.max(wp.float64(1.0) - adhesion_damage[i], wp.float64(0.0))) * u[i]
    for entry in range(tet_off[i], tet_off[i + 1]):
        item = tet_inc[entry]
        e = item[0]
        value = value + volume[e] * (stress[e] * grad[4 * e + item[1]])
    for entry in range(coh_off[i], coh_off[i + 1]):
        item = coh_inc[entry]
        k = item[0]
        corner = item[1]
        s = wp.float64(-wp.float64(1.0))
        if corner >= 4:
            s = wp.float64(1.0)
        value = value + s * coh_N[k][corner % 4] * coh_k[k] * coh_delta[k]
    for entry in range(con_off[i], con_off[i + 1]):
        item = con_inc[entry]
        value = value + con_N[item[0]][item[1]] * con_force[item[0]]
    if wp.dot(q[i] - rest[i], normal[i]) < wp.float64(0.0):
        value = value + foundation_k * area[i] * wp.dot(u[i], normal[i]) * normal[i]
    out[i] = value

@wp.kernel
def _apply_node(r:wp.array[wp.vec3d],inverse:wp.array[wp.mat33d],z:wp.array[wp.vec3d],state:wp.array[wp.float64],guard:bool):
    if guard and state[7]==wp.float64(0.):return
    i=wp.tid();z[i]=inverse[i]*r[i]

@wp.kernel
def _cg_copy(rhs:wp.array[wp.vec3d],r:wp.array[wp.vec3d],dx:wp.array[wp.vec3d]):
    i=wp.tid();r[i]=rhs[i];dx[i]=wp.vec3d(wp.float64(0.))

@wp.kernel
def _cg_init(r:wp.array[wp.vec3d],z:wp.array[wp.vec3d],p:wp.array[wp.vec3d],state:wp.array[wp.float64]):
    i=wp.tid();p[i]=z[i]
    wp.atomic_add(state,0,wp.dot(r[i],z[i]));wp.atomic_add(state,2,wp.dot(r[i],r[i]))

@wp.kernel
def _cg_rz(r:wp.array[wp.vec3d],z:wp.array[wp.vec3d],state:wp.array[wp.float64]):
    if state[7]!=wp.float64(0.):
        i=wp.tid();wp.atomic_add(state,3,wp.dot(r[i],z[i]))

@wp.kernel
def _loop_gate(state:wp.array[wp.float64],count:wp.array[int],condition:wp.array[int],maximum:int,increment:bool):
    if increment:count[0]=count[0]+1
    condition[0]=0
    if state[7]!=wp.float64(0.) and count[0]<maximum:condition[0]=1

@wp.kernel
def _norm2(rhs:wp.array[wp.vec3d],value:wp.array[wp.float64]):
    i=wp.tid();wp.atomic_add(value,0,wp.dot(rhs[i],rhs[i]))

@wp.kernel
def _trust_shift(q:wp.array[wp.vec3d],rhs:wp.array[wp.vec3d],inverse:wp.array[wp.mat33d],shift:wp.array[wp.float64],local:wp.array[wp.vec3d],inverse_moment:wp.array[wp.mat33d],nodes:int,radius:wp.float64,fixed:wp.array[int]):
    column=wp.tid();value=wp.float64(0.);mean=wp.vec3d(wp.float64(0.));center=wp.vec3d(wp.float64(0.))
    for j in range(nodes):
        mean=mean+rhs[column*nodes+j]/wp.float64(nodes);center=center+q[column*nodes+j]/wp.float64(nodes)
    moment=wp.mat33d(wp.float64(0.));torque=wp.vec3d(wp.float64(0.))
    for j in range(nodes):
        i=column*nodes+j;r=q[i]-center;local[i]=r
        moment=moment+wp.dot(r,r)*_identity()-wp.outer(r,r);torque=torque+wp.cross(r,rhs[i]-mean)
    J=wp.inverse(moment);inverse_moment[column]=J;omega=J*torque
    for j in range(nodes):value=wp.max(value,wp.length(rhs[column*nodes+j]-mean-wp.cross(omega,local[column*nodes+j]))/radius)
    for j in range(nodes):
        i=column*nodes+j;shift[i]=value
        if fixed[i]==0:
            A=_spin(local[i]);P=(wp.float64(1.)-wp.float64(1.)/wp.float64(nodes))*_identity()-A*J*wp.transpose(A)
            inverse[i]=wp.inverse(wp.inverse(inverse[i])+value*P)

@wp.func
def _spin(r:wp.vec3d):
    return wp.mat33d(wp.float64(0.),-r[2],r[1],r[2],wp.float64(0.),-r[0],-r[1],r[0],wp.float64(0.))

@wp.kernel
def _trust_action(u:wp.array[wp.vec3d],shift:wp.array[wp.float64],local:wp.array[wp.vec3d],inverse_moment:wp.array[wp.mat33d],out:wp.array[wp.vec3d],fixed:wp.array[int],state:wp.array[wp.float64],nodes:int):
    if state[7]!=wp.float64(0.):
        column=wp.tid();mean=wp.vec3d(wp.float64(0.))
        for j in range(nodes):mean=mean+u[column*nodes+j]/wp.float64(nodes)
        torque=wp.vec3d(wp.float64(0.))
        for j in range(nodes):torque=torque+wp.cross(local[column*nodes+j],u[column*nodes+j]-mean)
        omega=inverse_moment[column]*torque
        for j in range(nodes):
            i=column*nodes+j
            if fixed[i]==0:out[i]=out[i]+shift[i]*(u[i]-mean-wp.cross(omega,local[i]))

@wp.kernel
def _limit_deformation(dx:wp.array[wp.vec3d],nodes:int,maximum:wp.float64,search:wp.array[wp.float64]):
    column=wp.tid();mean=wp.vec3d(wp.float64(0.));length=wp.float64(0.)
    for j in range(nodes):mean=mean+dx[column*nodes+j]/wp.float64(nodes)
    for j in range(nodes):length=wp.max(length,wp.length(dx[column*nodes+j]-mean))
    if length>maximum:wp.atomic_min(search,0,maximum/length)

@wp.kernel
def _nonlinear_gate(norm:wp.array[wp.float64],count:wp.array[int],condition:wp.array[int],maximum:int,tolerance:wp.float64):
    condition[0]=0
    if (count[0]==0 or norm[0]>tolerance*tolerance) and count[0]<maximum:condition[0]=1

@wp.kernel
def _count(count:wp.array[int],total:wp.array[int]):
    count[0]=count[0]+1;total[0]=total[0]+1

@wp.kernel
def _cg_start(state: wp.array[wp.float64], absolute: wp.float64):
    state[4] = state[2]
    state[7] = wp.float64(0.0)
    if state[2] > wp.float64(absolute * absolute):
        state[7] = wp.float64(1.0)

@wp.kernel
def _cg_reset(state: wp.array[wp.float64]):
    if state[7] != wp.float64(0.0):
        state[1] = wp.float64(0.0)
        state[3] = wp.float64(0.0)
        state[4] = wp.float64(0.0)

@wp.kernel
def _cg_dot(p: wp.array[wp.vec3d], Ap: wp.array[wp.vec3d], state: wp.array[wp.float64]):
    if state[7] != wp.float64(0.0):
        i = wp.tid()
        wp.atomic_add(state, 1, wp.float64(wp.dot(p[i], Ap[i])))

@wp.kernel
def _cg_alpha(state: wp.array[wp.float64], errors: wp.array[int]):
    if state[7] != wp.float64(0.0):
        if state[1] > wp.float64(1e-35):
            state[5] = state[0] / state[1]
        else:
            state[7] = wp.float64(0.0)
            wp.atomic_max(errors, 0, 1)

@wp.kernel
def _cg_update(dx: wp.array[wp.vec3d], r: wp.array[wp.vec3d], p: wp.array[wp.vec3d], Ap: wp.array[wp.vec3d], state: wp.array[wp.float64]):
    if state[7] == wp.float64(0.0):
        return
    i = wp.tid()
    alpha = wp.float64(state[5])
    dx[i] = dx[i] + alpha * p[i]
    r[i] = r[i] - alpha * Ap[i]
    wp.atomic_add(state, 4, wp.float64(wp.dot(r[i], r[i])))

@wp.kernel
def _cg_beta(state: wp.array[wp.float64], relative: wp.float64, absolute: wp.float64):
    if state[7] != wp.float64(0.0):
        state[6] = state[3] / wp.max(state[0], wp.float64(1e-35))
        state[0] = state[3]
        if state[4] <= wp.max(wp.float64(absolute * absolute), wp.float64(relative * relative) * state[2]):
            state[7] = wp.float64(0.0)

@wp.kernel
def _cg_direction(z: wp.array[wp.vec3d], p: wp.array[wp.vec3d], state: wp.array[wp.float64]):
    if state[7] != wp.float64(0.0):
        i = wp.tid()
        p[i] = z[i] + wp.float64(state[6]) * p[i]

@wp.kernel
def _energy_bulk(q: wp.array[wp.vec3d], rest: wp.array[wp.vec3d], tet: wp.array[wp.vec4i], grad: wp.array[wp.vec3d], mu: wp.array[wp.float64], lam: wp.array[wp.float64], volume: wp.array[wp.float64], energy: wp.array[wp.float64], search: wp.array[wp.float64]):
    if search[2] != wp.float64(0.0):
        return
    e = wp.tid()
    F = _deformation(e, q, rest, tet, grad)
    R, P, value = _elastic(F, mu[e], lam[e])
    wp.atomic_add(energy, 0, wp.float64(value * volume[e]))
    wp.atomic_min(energy, 1, wp.float64(wp.determinant(F)))

@wp.kernel
def _energy_cohesive(q: wp.array[wp.vec3d], ids: wp.array[int], N: wp.array[wp.vec4d], coefficient: wp.array[wp.float64], energy: wp.array[wp.float64], search: wp.array[wp.float64]):
    if search[2] != wp.float64(0.0):
        return
    k = wp.tid()
    d = wp.vec3d(wp.float64(0.0))
    for j in range(4):
        d = d + N[k][j] * (q[ids[8 * k + j + 4]] - q[ids[8 * k + j]])
    wp.atomic_add(energy, 0, wp.float64(wp.float64(0.5) * coefficient[k] * wp.dot(d, d)))

@wp.kernel
def _energy_nodes(q: wp.array[wp.vec3d], rest: wp.array[wp.vec3d], pred: wp.array[wp.vec3d], mass: wp.array[wp.float64], external: wp.array[wp.vec3d], dt: wp.float64, area: wp.array[wp.float64], normal: wp.array[wp.vec3d], foundation_k: wp.float64, adhesion_k: wp.float64, adhesion_damage: wp.array[wp.float64], energy: wp.array[wp.float64], search: wp.array[wp.float64]):
    if search[2] != wp.float64(0.0):
        return
    i = wp.tid()
    d = q[i] - rest[i]
    dp = q[i] - pred[i]
    penetration = wp.min(wp.dot(d, normal[i]), wp.float64(0.0))
    value = wp.float64(0.5) * mass[i] / (dt * dt) * wp.dot(dp, dp) - wp.dot(external[i], d)
    value = value + wp.float64(0.5) * area[i] * (adhesion_k * wp.max(wp.float64(1.0) - adhesion_damage[i], wp.float64(0.0)) * wp.dot(d, d) + foundation_k * penetration * penetration)
    wp.atomic_add(energy, 0, wp.float64(value))

@wp.kernel
def _energy_contact(q: wp.array[wp.vec3d], ids: wp.array[wp.vec3i], N: wp.array[wp.vec3d], area: wp.array[wp.float64], tool: wp.array[wp.vec4d], stiffness: wp.float64, energy: wp.array[wp.float64], search: wp.array[wp.float64]):
    if search[2] != wp.float64(0.0):
        return
    k = wp.tid()
    v = ids[k]
    p = N[k][0] * q[v[0]] + N[k][1] * q[v[1]] + N[k][2] * q[v[2]]
    s = tool[0]
    if s[3] > wp.float64(0.0):
        penetration = wp.min(wp.length(p - wp.vec3d(s[0], s[1], s[2])) - s[3], wp.float64(0.0))
        wp.atomic_add(energy, 0, wp.float64(wp.float64(0.5) * stiffness * area[k] * penetration * penetration))

@wp.kernel
def _energy_reset(energy: wp.array[wp.float64], search: wp.array[wp.float64]):
    if search[2] == wp.float64(0.0):
        energy[0] = wp.float64(0.0)
        energy[1] = wp.float64(10000000000.0)

@wp.kernel
def _search_begin(search: wp.array[wp.float64]):
    search[0] = wp.float64(1.0)
    search[2] = wp.float64(0.0)
    search[3] = wp.float64(0.0)

@wp.kernel
def _search_slope(gradient:wp.array[wp.vec3d],dx:wp.array[wp.vec3d],search:wp.array[wp.float64]):
    i=wp.tid();wp.atomic_add(search,3,wp.dot(gradient[i],dx[i]))

@wp.kernel
def _limit_search_step(dx:wp.array[wp.vec3d],maximum:wp.float64,search:wp.array[wp.float64]):
    i=wp.tid();length=wp.length(dx[i])
    if length>maximum:wp.atomic_min(search,0,maximum/length)

@wp.kernel
def _search_base(energy: wp.array[wp.float64], search: wp.array[wp.float64],
                 remaining: wp.array[int], budget: int):
    search[1] = energy[0]
    remaining[0] = budget

@wp.kernel
def _trial(q: wp.array[wp.vec3d], dx: wp.array[wp.vec3d], trial: wp.array[wp.vec3d], search: wp.array[wp.float64]):
    if search[2] == wp.float64(0.0):
        i = wp.tid()
        trial[i] = q[i] + wp.float64(search[0]) * dx[i]

@wp.kernel
def _choose(energy: wp.array[wp.float64], search: wp.array[wp.float64], remaining: wp.array[int]):
    if search[2] == wp.float64(0.0):
        # A loose relative energy allowance accepts finite-force two-cycles
        # when unrelated stored energy dominates the local contact change.
        tolerance = wp.float64(1e-13) * wp.max(wp.abs(search[1]), wp.float64(1e-12))
        bound=search[1]+wp.float64(1e-4)*search[0]*search[3]+tolerance
        if energy[1] > wp.float64(0.05) and search[3]<=wp.float64(0.) and energy[0] <= bound:
            search[2] = wp.float64(1.0)
            remaining[0] = 0
        else:
            factor = wp.float64(0.5)
            # A steep, local contact barrier can consume all of the remaining
            # halvings. Fit the quadratic through the current value, slope and
            # rejected sample. Safeguard only the last three proposals. The
            # same energy decrease and element quality checks still apply.
            change = search[0] * search[3]
            bend = energy[0] - search[1] - change
            if (1 < remaining[0] and remaining[0] <= 4 and change < wp.float64(0.)
                    and bend > wp.float64(0.) and wp.isfinite(bend)):
                factor = wp.clamp(-wp.float64(0.5)*change / bend, wp.float64(0.1), factor)
            search[0] = factor * search[0]
            remaining[0] = remaining[0] - 1

@wp.kernel
def _accept(q: wp.array[wp.vec3d], trial: wp.array[wp.vec3d], search: wp.array[wp.float64], failed: wp.array[int]):
    i = wp.tid()
    if search[2] != wp.float64(0.0):
        q[i] = trial[i]
    elif i == 0:
        wp.atomic_add(failed, 0, 1)

@wp.func
def _damage(x: wp.float64, d0: wp.float64, df: wp.float64):
    result = wp.float64(0.0)
    if x > d0:
        result = wp.clamp(df * (x - d0) / wp.max(x * (df - d0), wp.float64(1e-30)), wp.float64(0.0), wp.float64(1.0))
    return result

@wp.kernel
def _damage_cohesive(delta: wp.array[wp.vec3d], normal0: wp.array[wp.vec3d], elements: wp.array[wp.vec2i], rotation: wp.array[wp.mat33d], stiffness: wp.array[wp.float64], peak: wp.array[wp.float64], Gc: wp.array[wp.float64], history: wp.array[wp.float64], damage: wp.array[wp.float64], increment: wp.array[wp.float64]):
    k = wp.tid()
    e = elements[k]
    n = (rotation[e[0]] + rotation[e[1]]) * normal0[k]
    n = n / wp.max(wp.length(n), wp.float64(1e-20))
    normal = wp.dot(delta[k], n)
    shear = delta[k] - normal * n
    effective = wp.sqrt(wp.max(normal, wp.float64(0.0)) * wp.max(normal, wp.float64(0.0)) + wp.dot(shear, shear))
    history[k] = wp.max(history[k], effective)
    old = damage[k]
    damage[k] = wp.max(old, _damage(history[k], peak[k] / stiffness[k], wp.float64(2.0) * Gc[k] / peak[k]))
    wp.atomic_max(increment, 0, damage[k] - old)

@wp.kernel
def _damage_adhesion(q: wp.array[wp.vec3d], rest: wp.array[wp.vec3d], area: wp.array[wp.float64], normal: wp.array[wp.vec3d], stiffness: wp.float64, peak: wp.float64, Gc: wp.float64, history: wp.array[wp.float64], damage: wp.array[wp.float64]):
    i = wp.tid()
    if area[i] > wp.float64(0.0) and stiffness > wp.float64(0.0):
        d = q[i] - rest[i]
        n = wp.dot(d, normal[i])
        shear = d - n * normal[i]
        x = wp.sqrt(wp.max(n, wp.float64(0.0)) * wp.max(n, wp.float64(0.0)) + wp.dot(shear, shear))
        history[i] = wp.max(history[i], x)
        damage[i] = wp.max(damage[i], _damage(history[i], peak / stiffness, wp.float64(2.0) * Gc / peak))

@wp.kernel
def _finish(q: wp.array[wp.vec3d], old: wp.array[wp.vec3d], v: wp.array[wp.vec3d], dt: wp.float64, errors: wp.array[int]):
    i = wp.tid()
    v[i] = (q[i] - old[i]) / dt
    if not wp.isfinite(wp.length(q[i])) or not wp.isfinite(wp.length(v[i])):
        wp.atomic_max(errors, 0, 2)

D = wp.float64

# Swept sample guards for translation with bounded column deformation.
#
# These reject complete sample tunnelling during line search; they are not
# exact rotating edge/edge CCD. Per-column nontranslation updates are bounded
# by the FEM trust radius, and column AABBs cover both trial endpoints.
_CCD_MODULE = wp.get_module(__package__ + ".layered_ccd")
@wp.kernel(module=_CCD_MODULE)
def flag(q:wp.array[wp.vec3d],trial:wp.array[wp.vec3d],threshold:D,condition:wp.array[int],search:wp.array[D]):
    if search[2]!=D(0.):return
    i=wp.tid()
    if wp.length(trial[i]-q[i])>threshold:wp.atomic_max(condition,0,1)


@wp.kernel(module=_CCD_MODULE)
def swept_bounds(q:wp.array[wp.vec3d],trial:wp.array[wp.vec3d],nodes:int,padding:float,lower:wp.array[wp.vec3],upper:wp.array[wp.vec3]):
    col=wp.tid();lo=wp.vec3d(D(1e20));hi=wp.vec3d(D(-1e20))
    for j in range(nodes):
        lo=wp.min(lo,wp.min(q[col*nodes+j],trial[col*nodes+j]));hi=wp.max(hi,wp.max(q[col*nodes+j],trial[col*nodes+j]))
    lower[col]=wp.vec3(float(lo[0])-padding,float(lo[1])-padding,float(lo[2])-padding)
    upper[col]=wp.vec3(float(hi[0])+padding,float(hi[1])+padding,float(hi[2])+padding)


@wp.func
def ray_triangle(p:wp.vec3d,d:wp.vec3d,a:wp.vec3d,b:wp.vec3d,c:wp.vec3d):
    e1=b-a;e2=c-a;h=wp.cross(d,e2);det=wp.dot(e1,h);hit=False;t=D(1e20)
    if wp.abs(det)>D(1e-25):
        v=p-a;u=wp.dot(v,h)/det;r=wp.cross(v,e1);w=wp.dot(d,r)/det;t=wp.dot(e2,r)/det
        hit=u>=D(0.) and w>=D(0.) and u+w<=D(1.) and t>D(1e-8) and t<D(.99999999)
    return hit,t


@wp.kernel(module=_CCD_MODULE)
def columns(q:wp.array[wp.vec3d],trial:wp.array[wp.vec3d],samples:wp.array[wp.vec3i],weights:wp.array[wp.vec3d],owners:wp.array[int],
            nodes:int,count:int,bvh:wp.uint64,faces:wp.array[wp.vec3i],face_count:int,shared:wp.array[int],broken:wp.array[int],
            condition:wp.array[int],energy:wp.array[D]):
    if condition[0]==0:return
    i=wp.tid();ids=samples[i];N=weights[i];start=N[0]*q[ids[0]]+N[1]*q[ids[1]]+N[2]*q[ids[2]]
    end=N[0]*trial[ids[0]]+N[1]*trial[ids[1]]+N[2]*trial[ids[2]]
    lo=wp.min(start,end);hi=wp.max(start,end);low=wp.vec3(float(lo[0])-1e-6,float(lo[1])-1e-6,float(lo[2])-1e-6)
    high=wp.vec3(float(hi[0])+1e-6,float(hi[1])+1e-6,float(hi[2])+1e-6);query=wp.bvh_query_aabb(bvh,low,high);col=int(0)
    while wp.bvh_query_next(query,col):
        if col==owners[i]:continue
        vertex=shared[owners[i]*count+col]
        if vertex>=0 and broken[vertex]==0:continue
        shift=wp.vec3d(D(0.))
        for j in range(nodes):shift=shift+(trial[col*nodes+j]-q[col*nodes+j])/D(nodes)
        relative=end-shift;delta=relative-start
        if wp.length(delta)<D(1e-10):continue
        start_in=inside(q,start,faces,col,face_count);end_in=inside(q,relative,faces,col,face_count)
        if end_in:continue  # Finite penetration activates the implicit penalty.
        near=D(1e30);outward=wp.vec3d(D(0.));crossing=bool(False)
        for k in range(face_count):
            f=faces[col*face_count+k];a=q[f[0]];b=q[f[1]];c=q[f[2]]
            hit,t=ray_triangle(start,delta,a,b,c)
            if hit and wp.dot(wp.cross(b-a,c-a),delta)<D(0.):crossing=True
            n=wp.cross(b-a,c-a);n=n/wp.max(wp.length(n),D(1e-30));distance=wp.abs(wp.dot(start-a,n))
            if distance<near:near=distance;outward=n
        if (not start_in and crossing) or (start_in and wp.dot(delta,outward)<D(0.)):wp.atomic_min(energy,1,D(-1.))


@wp.kernel(module=_CCD_MODULE)
def static_mesh(q:wp.array[wp.vec3d],trial:wp.array[wp.vec3d],samples:wp.array[wp.vec3i],weights:wp.array[wp.vec3d],
                rotation:wp.array[wp.mat33d],offset:wp.array[wp.vec3d],mesh:wp.uint64,bvh:wp.uint64,vertices:wp.array[wp.vec3d],faces:wp.array[wp.vec3i],
                vertex_normal:wp.array[wp.vec3d],edge_normal:wp.array[wp.vec3d],band:D,padding:float,condition:wp.array[int],energy:wp.array[D]):
    if condition[0]==0:return
    i=wp.tid();ids=samples[i];N=weights[i];start=rotation[0]*(N[0]*q[ids[0]]+N[1]*q[ids[1]]+N[2]*q[ids[2]])+offset[0]
    end=rotation[0]*(N[0]*trial[ids[0]]+N[1]*trial[ids[1]]+N[2]*trial[ids[2]])+offset[0];delta=end-start;length=wp.length(delta)
    if length<D(1e-10):return
    a=wp.vec3(float(start[0]),float(start[1]),float(start[2]))
    first,n=static_geometry(q,ids,N,rotation[0],offset[0],mesh,bvh,vertices,faces,vertex_normal,edge_normal,band,padding)
    last,last_n=static_geometry(trial,ids,N,rotation[0],offset[0],mesh,bvh,vertices,faces,vertex_normal,edge_normal,band,padding)
    if last<D(0.):return
    direction=wp.vec3(float(delta[0]/length),float(delta[1]/length),float(delta[2]/length));ray=wp.mesh_query_ray(mesh,a,direction,float(length))
    if first>=D(0.) and ray.result and ray.t>1e-8 and wp.dot(ray.normal,direction)<0.:wp.atomic_min(energy,1,D(-1.))
    elif first<D(0.):
        if wp.dot(rotation[0]*n,delta)<D(0.):wp.atomic_min(energy,1,D(-1.))


# GPU principal-column block Jacobi for the layered implicit operator.
#
# Each block contains every displacement DOF of one triangular thickness
# column. Cholesky preserves its coupled translation/rotation/thickness modes;
# only preconditioning changes, not physical forces or the matrix-free action.
_PRECONDITIONER_MODULE = wp.get_module(__package__ + ".layered_preconditioner")
@wp.func
def spin(r:wp.vec3d):
    return wp.mat33d(D(0.),-r[2],r[1],r[2],D(0.),-r[0],-r[1],r[0],D(0.))


@functools.lru_cache(None)
def _column_kernels(nodes):
    size=3*nodes;inverse_nodes=1.0/nodes
    Matrix=wp.types.matrix(shape=(size,size),dtype=D)
    Vector=wp.types.vector(length=size,dtype=D)

    @wp.kernel(module=_PRECONDITIONER_MODULE)
    def build(inverse:wp.array[wp.mat33d],fixed:wp.array[int],tet:wp.array[wp.vec4i],grad:wp.array[wp.vec3d],
        volume:wp.array[D],mu:wp.array[D],lam:wp.array[D],rot:wp.array[wp.mat33d],toff:wp.array[int],tinc:wp.array[wp.vec2i],
        coff:wp.array[int],cinc:wp.array[wp.vec2i],cids:wp.array[int],N:wp.array[wp.vec4d],ck:wp.array[D],
        poff:wp.array[int],pinc:wp.array[wp.vec2i],pids:wp.array[wp.vec3i],pN:wp.array[wp.vec3d],pn:wp.array[wp.vec3d],pk:wp.array[D],
        shift:wp.array[D],local:wp.array[wp.vec3d],inverse_moment:wp.array[wp.mat33d],extra:wp.array[D],factors:wp.array[D],errors:wp.array[int]):
        column=wp.tid();base=column*nodes;A=Matrix(D(0.));L=Matrix(D(0.))
        for i in range(nodes):
            node=base+i;diag=wp.inverse(inverse[node])
            for a in range(3):
                for b in range(3):A[3*i+a,3*i+b]=diag[a,b]
            if fixed[node]!=0:continue
            for entry in range(toff[node],toff[node+1]):
                item=tinc[entry];e=item[0];gi=grad[4*e+item[1]];ri=rot[e]*gi
                for corner in range(4):
                    other=tet[e][corner];j=other-base
                    if other!=node and fixed[other]==0:
                        gj=grad[4*e+corner];rj=rot[e]*gj
                        block=volume[e]*(mu[e]*wp.dot(gi,gj)*wp.identity(n=3,dtype=D)+mu[e]*wp.outer(rj,ri)+lam[e]*wp.outer(ri,rj))
                        for a in range(3):
                            for b in range(3):A[3*i+a,3*j+b]=A[3*i+a,3*j+b]+block[a,b]
            for entry in range(coff[node],coff[node+1]):
                item=cinc[entry];k=item[0];corner=item[1];side=(corner//4)*4
                for c in range(4):
                    other=cids[8*k+side+c];j=other-base
                    if other!=node and fixed[other]==0:
                        value=ck[k]*N[k][corner%4]*N[k][c]
                        for a in range(3):A[3*i+a,3*j+a]=A[3*i+a,3*j+a]+value
            for entry in range(poff[node],poff[node+1]):
                item=pinc[entry];k=item[0];Ni=pN[k][item[1]]
                for c in range(3):
                    other=pids[k][c];j=other-base
                    if other!=node and fixed[other]==0:
                        block=pk[k]*Ni*pN[k][c]*wp.outer(pn[k],pn[k])
                        for a in range(3):
                            for b in range(3):A[3*i+a,3*j+b]=A[3*i+a,3*j+b]+block[a,b]
        for i in range(nodes):
            if fixed[base+i]!=0:continue
            for j in range(nodes):
                if i!=j and fixed[base+j]==0:
                    block=-shift[base+i]*(D(inverse_nodes)*wp.identity(n=3,dtype=D)+spin(local[base+i])*inverse_moment[column]*wp.transpose(spin(local[base+j])))
                    for a in range(3):
                        for b in range(3):A[3*i+a,3*j+b]=A[3*i+a,3*j+b]+block[a,b]
        for i in range(size):
            if fixed[base+i//3]!=0:continue
            for j in range(size):
                if fixed[base+j//3]==0:A[i,j]=A[i,j]+extra[column*size*size+i*size+j]
        for i in range(size):
            for j in range(i+1):
                value=D(.5)*(A[i,j]+A[j,i])
                for k in range(j):value=value-L[i,k]*L[j,k]
                if i==j:
                    if value<=D(0.):wp.atomic_max(errors,0,3)
                    L[i,j]=wp.sqrt(wp.max(value,D(1e-30)))
                else:L[i,j]=value/L[j,j]
        for i in range(size):
            for j in range(size):factors[column*size*size+i*size+j]=L[i,j]

    @wp.kernel(module=_PRECONDITIONER_MODULE)
    def invert(factors:wp.array[D],inverse:wp.array[D]):
        thread=wp.tid();column=thread//size;unit=thread%size;offset=column*size*size;x=Vector(D(0.));y=Vector(D(0.))
        for i in range(size):
            value=D(0.)
            if i==unit:value=D(1.)
            for j in range(i):value=value-factors[offset+i*size+j]*y[j]
            y[i]=value/factors[offset+i*size+i]
        for reverse in range(size):
            i=size-1-reverse;value=y[i]
            for j in range(i+1,size):value=value-factors[offset+j*size+i]*x[j]
            x[i]=value/factors[offset+i*size+i]
        for i in range(size):inverse[offset+i*size+unit]=x[i]

    @wp.kernel(module=_PRECONDITIONER_MODULE)
    def apply(rhs:wp.array[wp.vec3d],out:wp.array[wp.vec3d],inverse:wp.array[D],state:wp.array[D],guard:bool):
        if guard and state[7]==D(0.):return
        node=wp.tid();column=node//nodes;local=node%nodes;offset=column*size*size;result=wp.vec3d(D(0.))
        for k in range(size):
            value=rhs[column*nodes+k//3][k%3]
            for a in range(3):result[a]=result[a]+inverse[offset+(3*local+a)*size+k]*value
        out[node]=result
    return build,invert,apply


# GPU additive rigid-component coarse correction for layered PCG.
#
# Components use strong cohesive connections only to choose a coarse space.
# The coarse matrices include every actual cohesive/contact tangent, including
# weak connections across coarse components. No physical bond is removed.
_COARSE_MODULE = wp.get_module(__package__ + ".layered_coarse")
M6=wp.types.matrix(shape=(6,6),dtype=D)
V6=wp.types.vector(length=6,dtype=D)


@wp.func
def mode(k:int,r:wp.vec3d):
    axis=wp.vec3d(D(0.));axis[k%3]=D(1.)
    if k<3:return axis
    return wp.cross(axis,r)


@wp.kernel(module=_COARSE_MODULE)
def _init(label:wp.array[int]):
    i=wp.tid();label[i]=i


@wp.func
def root(label:wp.array[int],node:int):
    result=node
    while label[result]!=result:result=label[result]
    return result


@wp.kernel(module=_COARSE_MODULE)
def _union(label:wp.array[int],pair:wp.array[wp.vec2i],damage:wp.array[D],edge:wp.array[int],changed:wp.array[int]):
    i=wp.tid()
    if damage[i]<D(.9):
        ids=pair[edge[i]];a=root(label,ids[0]);b=root(label,ids[1]);lo=wp.min(a,b);hi=wp.max(a,b)
        if hi!=lo:
            old=wp.atomic_min(label,hi,lo)
            if old>lo:wp.atomic_max(changed,0,1)


@wp.kernel(module=_COARSE_MODULE)
def _compress(label:wp.array[int]):
    i=wp.tid();wp.atomic_min(label,i,root(label,i))


@wp.kernel(module=_COARSE_MODULE)
def _centroid(q:wp.array[wp.vec3d],mass:wp.array[D],label:wp.array[int],nodes:int,weight:wp.array[D],position:wp.array[wp.vec3d]):
    col=wp.tid();m=D(0.);p=wp.vec3d(D(0.))
    for k in range(nodes):
        i=col*nodes+k;m=m+mass[i];p=p+mass[i]*q[i]
    wp.atomic_add(weight,label[col],m);wp.atomic_add(position,label[col],p)


@wp.kernel(module=_COARSE_MODULE)
def _divide(weight:wp.array[D],position:wp.array[wp.vec3d]):
    i=wp.tid()
    if weight[i]>D(0.):position[i]=position[i]/weight[i]


@wp.kernel(module=_COARSE_MODULE)
def _basis(q:wp.array[wp.vec3d],label:wp.array[int],center:wp.array[wp.vec3d],nodes:int,k:int,fixed:wp.array[int],p:wp.array[wp.vec3d],state:wp.array[D]):
    i=wp.tid();state[7]=D(1.);p[i]=wp.vec3d(D(0.))
    if fixed[i]==0:p[i]=mode(k,q[i]-center[label[i//nodes]])


@wp.kernel(module=_COARSE_MODULE)
def _assemble(q:wp.array[wp.vec3d],Ap:wp.array[wp.vec3d],label:wp.array[int],center:wp.array[wp.vec3d],nodes:int,k:int,
              fixed:wp.array[int],matrix:wp.array[D]):
    col=wp.tid();component=label[col];force=wp.vec3d(D(0.));torque=wp.vec3d(D(0.))
    for j in range(nodes):
        i=col*nodes+j
        if fixed[i]==0:force=force+Ap[i];torque=torque+wp.cross(q[i]-center[component],Ap[i])
    for a in range(3):
        wp.atomic_add(matrix,component*36+a*6+k,force[a]);wp.atomic_add(matrix,component*36+(a+3)*6+k,torque[a])


@wp.func
def cross_correction(a:int,b:int,ra:wp.vec3d,rb:wp.vec3d,H:wp.mat33d,matrix:wp.array[D]):
    if a!=b:
        for i in range(6):
            for j in range(6):
                value=wp.dot(mode(i,ra),H*mode(j,rb))
                wp.atomic_add(matrix,a*36+i*6+j,value)
                wp.atomic_add(matrix,b*36+j*6+i,value)


@wp.kernel(module=_COARSE_MODULE)
def _coarse_cohesive(q:wp.array[wp.vec3d],ids:wp.array[int],N:wp.array[wp.vec4d],k:wp.array[D],label:wp.array[int],center:wp.array[wp.vec3d],nodes:int,matrix:wp.array[D]):
    i=wp.tid()
    if k[i]<=D(0.):return
    a=label[ids[8*i]//nodes];b=label[ids[8*i+4]//nodes]
    if a!=b:
        p=wp.vec3d(D(0.));r=wp.vec3d(D(0.))
        for j in range(4):p=p+N[i][j]*q[ids[8*i+j]];r=r+N[i][j]*q[ids[8*i+4+j]]
        cross_correction(a,b,p-center[a],r-center[b],k[i]*wp.identity(n=3,dtype=D),matrix)


@wp.kernel(module=_COARSE_MODULE)
def _contacts(q:wp.array[wp.vec3d],pair:wp.array[wp.vec4i],samples:wp.array[wp.vec3i],weights:wp.array[wp.vec3d],bary:wp.array[wp.vec3d],
              normal:wp.array[wp.vec3d],k:wp.array[D],active:wp.array[int],count:wp.array[int],label:wp.array[int],center:wp.array[wp.vec3d],nodes:int,matrix:wp.array[D]):
    index=wp.tid()
    if index>=count[0]:return
    i=active[index];ids=pair[i];source=samples[ids[0]];S=weights[ids[0]];N=bary[i];a=label[source[0]//nodes];b=label[ids[1]//nodes]
    if a!=b:
        p=S[0]*q[source[0]]+S[1]*q[source[1]]+S[2]*q[source[2]];r=N[0]*q[ids[1]]+N[1]*q[ids[2]]+N[2]*q[ids[3]]
        cross_correction(a,b,p-center[a],r-center[b],k[i]*wp.outer(normal[i],normal[i]),matrix)


@wp.kernel(module=_COARSE_MODULE)
def _invert(matrix:wp.array[D],weight:wp.array[D],inverse:wp.array[D],errors:wp.array[int]):
    col=wp.tid();L=M6(D(0.));base=36*col
    if weight[col]<=D(0.):return
    scale=D(0.)
    for i in range(6):scale=wp.max(scale,wp.abs(matrix[base+6*i+i]))
    for i in range(6):
        for j in range(i+1):
            value=D(.5)*(matrix[base+6*i+j]+matrix[base+6*j+i])
            if i==j:value=value+wp.max(scale*D(1e-14),D(1e-20))
            for k in range(j):value=value-L[i,k]*L[j,k]
            if i==j:
                if value<D(-1e-10)*wp.max(scale,D(1.)):wp.atomic_max(errors,0,7)
                L[i,j]=wp.sqrt(wp.max(value,D(1e-20)))
            else:L[i,j]=value/L[j,j]
    for unit in range(6):
        x=V6(D(0.));y=V6(D(0.))
        for i in range(6):
            value=D(0.)
            if i==unit:value=D(1.)
            for j in range(i):value=value-L[i,j]*y[j]
            y[i]=value/L[i,i]
        for reverse in range(6):
            i=5-reverse;value=y[i]
            for j in range(i+1,6):value=value-L[j,i]*x[j]
            x[i]=value/L[i,i]
        for i in range(6):inverse[base+6*i+unit]=x[i]


@wp.kernel(module=_COARSE_MODULE)
def _rhs(q:wp.array[wp.vec3d],r:wp.array[wp.vec3d],label:wp.array[int],center:wp.array[wp.vec3d],nodes:int,fixed:wp.array[int],rhs:wp.array[D],state:wp.array[D],guard:bool):
    if guard and state[7]==D(0.):return
    col=wp.tid();component=label[col];force=wp.vec3d(D(0.));torque=wp.vec3d(D(0.))
    for j in range(nodes):
        i=col*nodes+j
        if fixed[i]==0:force=force+r[i];torque=torque+wp.cross(q[i]-center[component],r[i])
    for a in range(3):wp.atomic_add(rhs,component*6+a,force[a]);wp.atomic_add(rhs,component*6+a+3,torque[a])


@wp.kernel(module=_COARSE_MODULE)
def _apply(q:wp.array[wp.vec3d],out:wp.array[wp.vec3d],label:wp.array[int],center:wp.array[wp.vec3d],nodes:int,fixed:wp.array[int],rhs:wp.array[D],inverse:wp.array[D],state:wp.array[D],guard:bool):
    if guard and state[7]==D(0.):return
    col=wp.tid();component=label[col];x=V6(D(0.))
    for i in range(6):
        for j in range(6):x[i]=x[i]+inverse[component*36+i*6+j]*rhs[component*6+j]
    t=wp.vec3d(x[0],x[1],x[2]);w=wp.vec3d(x[3],x[4],x[5])
    for j in range(nodes):
        i=col*nodes+j
        if fixed[i]==0:out[i]=out[i]+t+wp.cross(w,q[i]-center[component])


class RigidCoarse:
    def __init__(self,model):
        self.model=model;self.nodes=model.topology['node_ids'].shape[1]*3;self.columns=len(model.topology['node_ids'])
        def zeros(n,t):return wp.zeros(n,dtype=t,device=model.device)
        self.label=zeros(self.columns,int);self.changed=zeros(1,int)
        self.edge=wp.array(model.topology['cohesive_edge'],dtype=int,device=model.device)
        self.pair=wp.array(model.topology['edge_faces'],dtype=wp.vec2i,device=model.device)
        self.mass=zeros(self.columns,D);self.center=zeros(self.columns,wp.vec3d);self.matrix=zeros(self.columns*36,D)
        self.inverse=zeros(self.columns*36,D);self.rhs=zeros(self.columns*6,D)

    def prepare(self):
        m=self.model;launch=m._launch;launch(_init,self.columns,[self.label])
        for _ in range(16):
            self.changed.zero_();launch(_union,len(m.damage),[self.label,self.pair,m.damage,self.edge,self.changed]);launch(_compress,self.columns,[self.label])
        self.mass.zero_();self.center.zero_();self.matrix.zero_()
        launch(_centroid,self.columns,[m.q,m.mass,self.label,self.nodes,self.mass,self.center]);launch(_divide,self.columns,[self.mass,self.center])
        for k in range(6):
            launch(_basis,len(m.q),[m.q,self.label,self.center,self.nodes,k,m.fixed,m.p,m.state]);m._action()
            launch(_assemble,self.columns,[m.q,m.Ap,self.label,self.center,self.nodes,k,m.fixed,self.matrix])
        launch(_coarse_cohesive,len(m.damage),[m.q,m.coh_ids,m.coh_N,m.coh_k,self.label,self.center,self.nodes,self.matrix])
        mechanisms=getattr(m.contact,'mechanisms',[m.contact]) if m.contact is not None else []
        for c in mechanisms:
            if hasattr(c,'pairs'):
                launch(_contacts,len(c.active),[m.q,c.pairs,c.site_ids,c.site_N,c.bary,c.normal,c.coefficient,c.active,c.active_count,self.label,self.center,self.nodes,self.matrix])
        launch(_invert,self.columns,[self.matrix,self.mass,self.inverse,m.errors])

    def apply(self,r,z,guard):
        m=self.model;self.rhs.zero_()
        m._launch(_rhs,self.columns,[m.q,r,self.label,self.center,self.nodes,m.fixed,self.rhs,m.state,guard])
        m._launch(_apply,self.columns,[m.q,z,self.label,self.center,self.nodes,m.fixed,self.rhs,self.inverse,m.state,guard])


class DeviceLayeredFEM:
    """Fixed-capacity GPU layered volume prototype with explicit diagnostics.

    Interface traction is an objective isotropic cohesive spring with a
    tension/shear history. Attach a contact mechanism for sampled reclosure,
    self contact and static-mesh collision. Contact is disabled by default.
    Outer contact is a three-point surface integral against one live sphere.
    Foundation and adhesion act at inner nodes and are effective supports.
    """
    def __init__(self,positions,faces,materials=None,*,device='cuda:0',dt=1/240,
                 nonlinear_iterations=4,pcg_iterations=128,damage_rounds=2,line_search_steps=8,
                 relative_tolerance=1e-4,absolute_tolerance=1e-7,damping=5.,
                 contact_stiffness_pa_m=3.e9,foundation_stiffness_pa_m=0.,adhesion_stiffness_pa_m=0.,
                 adhesion_peak_pa=1.e4,adhesion_energy_j_m2=2.,maximum_newton_step_m=0.,preconditioner="node",nonlinear_tolerance_n=1e-5,conditional_graph=False,trust_regularization=False,rigid_coarse=False):
        device = cuda_device(device)
        if not math.isfinite(dt) or dt<=0:raise ValueError('positive finite dt required')
        for value in (nonlinear_iterations,pcg_iterations,line_search_steps):
            if type(value)!=int or value<1:raise ValueError('positive integer solve budgets required')
        if type(damage_rounds)!=int or damage_rounds<0:raise ValueError('nonnegative damage rounds required')
        coefficients=(relative_tolerance,absolute_tolerance,damping,contact_stiffness_pa_m,foundation_stiffness_pa_m,adhesion_stiffness_pa_m,maximum_newton_step_m,nonlinear_tolerance_n)
        if any(not math.isfinite(x) or x<0 for x in coefficients):raise ValueError('finite nonnegative solver coefficients required')
        if adhesion_stiffness_pa_m>0 and (adhesion_peak_pa<=0 or adhesion_energy_j_m2<=0 or 2*adhesion_energy_j_m2/adhesion_peak_pa<=adhesion_peak_pa/adhesion_stiffness_pa_m):
            raise ValueError('admissible positive adhesion law required')
        if preconditioner not in ('node','column'):raise ValueError('preconditioner must be node or column')
        self.block_factors = None
        self.preconditioner=preconditioner;self.contact=None
        self.topology=layered_columns(positions,faces,materials or [RindLayer()]*(len(positions)-1))
        self.device=device;self.dt=float(dt);self.time=0.;self.nonlinear_iterations=nonlinear_iterations
        self.pcg_iterations=pcg_iterations;self.damage_rounds=damage_rounds;self.line_search_steps=line_search_steps
        self.maximum_newton_step=float(maximum_newton_step_m)
        self.nonlinear_tolerance=float(nonlinear_tolerance_n);self.conditional_graph=bool(conditional_graph);self._capturing=False
        self.trust_regularization=bool(trust_regularization);self.rigid_coarse=bool(rigid_coarse);self.coarse=None
        self.rtol=float(relative_tolerance);self.atol=float(absolute_tolerance);self.damping=float(damping)
        self.contact_stiffness=float(contact_stiffness_pa_m);self.foundation_stiffness=float(foundation_stiffness_pa_m)
        self.adhesion_stiffness=float(adhesion_stiffness_pa_m);self.adhesion_peak=float(adhesion_peak_pa);self.adhesion_energy=float(adhesion_energy_j_m2)
        t=self.topology
        def array(value,dtype):return wp.array(np.asarray(value),dtype=dtype,device=self.device)
        def zeros(n,dtype):return wp.zeros(n,dtype=dtype,device=self.device)
        self.rest=array(t['rest'],wp.vec3d);self.q=wp.clone(self.rest);self.old=wp.clone(self.rest);self.pred=wp.clone(self.rest)
        self.target=wp.clone(self.rest);self.v=wp.zeros_like(self.rest);self.fixed=zeros(len(self.q),int);self.external_force=wp.zeros_like(self.q)
        self.tet=array(t['tetra'],wp.vec4i);self.grad=array(t['gradients'].reshape(-1,3),wp.vec3d)
        self.mass=array(t['mass'],wp.float64);self.volume=array(t['volume'],wp.float64);self.mu=array(t['mu'],wp.float64);self.lam=array(t['lam'],wp.float64)
        self.tet_off=array(t['tetra_offsets'],int);self.tet_inc=array(t['tetra_entries'],wp.vec2i)
        self.rotation=zeros(len(self.tet),wp.mat33d);self.stress=wp.zeros_like(self.rotation);self.stress_action=wp.zeros_like(self.rotation)
        self.jacobian=zeros(len(self.tet),wp.float64)
        self.coh_ids=array(t['cohesive_ids'].ravel(),int);self.coh_N=array(t['cohesive_weights'],wp.vec4d);self.coh_area=array(t['cohesive_area'],wp.float64)
        self.coh_normal=array(t['cohesive_normals'],wp.vec3d);self.coh_elements=array(t['cohesive_elements'],wp.vec2i)
        self.coh_off=array(t['cohesive_offsets'],int);self.coh_inc=array(t['cohesive_entries'],wp.vec2i)
        self.coh_stiffness=array([t['materials'][k].cohesive_stiffness_pa_m for k in t['cohesive_layer']],wp.float64)
        self.coh_peak=array([t['materials'][k].peak_traction_pa for k in t['cohesive_layer']],wp.float64)
        self.coh_Gc=array([t['materials'][k].fracture_energy_j_m2 for k in t['cohesive_layer']],wp.float64)
        self.damage=zeros(len(self.coh_N),wp.float64);self.history=wp.zeros_like(self.damage);self.damage_increment=zeros(1,wp.float64)
        self.coh_delta=zeros(len(self.coh_N),wp.vec3d);self.coh_action=wp.zeros_like(self.coh_delta);self.coh_k=wp.zeros_like(self.damage)
        self.con_ids=array(t['contact_ids'],wp.vec3i);self.con_N=array(t['contact_weights'],wp.vec3d);self.con_area=array(t['contact_area'],wp.float64)
        self.con_off=array(t['contact_offsets'],int);self.con_inc=array(t['contact_entries'],wp.vec2i)
        self.con_normal=zeros(len(self.con_N),wp.vec3d);self.con_force=wp.zeros_like(self.con_normal);self.con_action=wp.zeros_like(self.con_normal)
        self.con_k=zeros(len(self.con_N),wp.float64);self.tool=array([[0.,0.,0.,0.]],wp.vec4d)
        self.substrate_area=array(t['substrate_area'],wp.float64);self.substrate_normal=array(t['substrate_normal'],wp.vec3d)
        self.adhesion_damage=zeros(len(self.q),wp.float64);self.adhesion_history=wp.zeros_like(self.adhesion_damage)
        self.gradient=wp.zeros_like(self.q);self.rhs=wp.zeros_like(self.q);self.inverse_diagonal=zeros(len(self.q),wp.mat33d)
        self.z=wp.zeros_like(self.q);self.dx=wp.zeros_like(self.q);self.r=wp.zeros_like(self.q);self.p=wp.zeros_like(self.q);self.Ap=wp.zeros_like(self.q);self.trial=wp.zeros_like(self.q)
        self.state=zeros(8,wp.float64);self.energy=zeros(2,wp.float64);self.search=zeros(4,wp.float64)
        self.search_remaining = zeros(1, int)
        self.cg_count=zeros(1,int);self.cg_condition=zeros(1,int);self.nl_count=zeros(1,int);self.nl_condition=zeros(1,int)
        self.nl_norm=zeros(1,wp.float64);self.nl_total=zeros(1,int)
        self.tangent_shift=zeros(len(self.q),wp.float64)
        self.trust_local=zeros(len(self.q),wp.vec3d);self.trust_inverse_moment=zeros(len(t['node_ids']),wp.mat33d)
        self.column_extra=zeros(len(t['node_ids'])*(t['node_ids'].shape[1]*9)**2,wp.float64)
        self.errors=zeros(1,int);self.failed_searches=zeros(1,int);self._warm=False;self._graph=None

    def _prepare_preconditioner(self):
        if self.trust_regularization:
            nodes=self.topology['node_ids'].shape[1]*3
            self._launch(_trust_shift,len(self.q)//nodes,[self.q,self.rhs,self.inverse_diagonal,self.tangent_shift,self.trust_local,self.trust_inverse_moment,nodes,self.maximum_newton_step or 1e-4,self.fixed])
        if self.preconditioner=='column':
            nodes=self.topology['node_ids'].shape[1]*3
            build,invert,self._block_apply=_column_kernels(nodes)
            if self.block_factors is None:
                self.block_factors=wp.zeros(len(self.q)//nodes*(3*nodes)**2,dtype=wp.float64,device=self.device)
                self.block_inverse=wp.zeros_like(self.block_factors)
            self._launch(build,len(self.q)//nodes,[self.inverse_diagonal,self.fixed,self.tet,self.grad,self.volume,self.mu,self.lam,self.rotation,
                self.tet_off,self.tet_inc,self.coh_off,self.coh_inc,self.coh_ids,self.coh_N,self.coh_k,
                self.con_off,self.con_inc,self.con_ids,self.con_N,self.con_normal,self.con_k,self.tangent_shift,self.trust_local,self.trust_inverse_moment,self.column_extra,self.block_factors,self.errors])
            self._launch(invert,len(self.q)*3,[self.block_factors,self.block_inverse])
        if self.rigid_coarse:
            if self.coarse is None:
                self.coarse=RigidCoarse(self)
            self.coarse.prepare()

    def _precondition(self,r,z,guard=False):
        if self.preconditioner=='column':
            self._launch(self._block_apply,len(self.q),[r,z,self.block_inverse,self.state,guard])
        else:self._launch(_apply_node,len(self.q),[r,self.inverse_diagonal,z,self.state,guard])
        if self.rigid_coarse:self.coarse.apply(r,z,guard)

    def _launch(self,kernel,n,args):
        if n:wp.launch(kernel,n,inputs=args,device=self.device)

    def _terms(self):
        self._launch(_bulk,len(self.tet),[self.q,self.rest,self.tet,self.grad,self.mu,self.lam,self.rotation,self.stress,self.jacobian])
        self._launch(_cohesive,len(self.damage),[self.q,self.coh_ids,self.coh_N,self.coh_area,self.coh_stiffness,self.damage,self.coh_delta,self.coh_k])
        self._launch(_contact,len(self.con_N),[self.q,self.con_ids,self.con_N,self.con_area,self.tool,self.contact_stiffness,self.con_normal,self.con_force,self.con_k])
        if self.contact is not None:
            self.column_extra.zero_();self.contact.terms()

    def _residual(self):
        self._launch(_residual,len(self.q),[self.q,self.rest,self.pred,self.mass,self.external_force,self.fixed,self.dt,
            self.tet_off,self.tet_inc,self.grad,self.volume,self.mu,self.lam,self.rotation,self.stress,
            self.coh_off,self.coh_inc,self.coh_N,self.coh_delta,self.coh_k,
            self.con_off,self.con_inc,self.con_N,self.con_normal,self.con_force,self.con_k,
            self.substrate_area,self.substrate_normal,self.foundation_stiffness,self.adhesion_stiffness,self.adhesion_damage,
            self.gradient,self.rhs,self.inverse_diagonal])
        if self.contact is not None:self.contact.residual()

    def _action(self):
        self._launch(_bulk_action,len(self.tet),[self.p,self.tet,self.grad,self.mu,self.lam,self.rotation,self.stress_action,self.state])
        self._launch(_cohesive_action,len(self.damage),[self.p,self.coh_ids,self.coh_N,self.coh_action,self.state])
        self._launch(_contact_action,len(self.con_N),[self.p,self.con_ids,self.con_N,self.con_normal,self.con_k,self.con_action,self.state])
        self._launch(_node_action,len(self.q),[self.p,self.q,self.rest,self.mass,self.fixed,self.dt,
            self.tet_off,self.tet_inc,self.grad,self.volume,self.stress_action,
            self.coh_off,self.coh_inc,self.coh_N,self.coh_action,self.coh_k,
            self.con_off,self.con_inc,self.con_N,self.con_action,
            self.substrate_area,self.substrate_normal,self.foundation_stiffness,self.adhesion_stiffness,self.adhesion_damage,self.Ap,self.state])
        if self.contact is not None:self.contact.action()
        if self.trust_regularization:self._launch(_trust_action,len(self.q)//(self.topology['node_ids'].shape[1]*3),[self.p,self.tangent_shift,self.trust_local,self.trust_inverse_moment,self.Ap,self.fixed,self.state,self.topology['node_ids'].shape[1]*3])

    def _potential(self,q):
        self._launch(_energy_reset,1,[self.energy,self.search])
        self._launch(_energy_bulk,len(self.tet),[q,self.rest,self.tet,self.grad,self.mu,self.lam,self.volume,self.energy,self.search])
        self._launch(_energy_cohesive,len(self.damage),[q,self.coh_ids,self.coh_N,self.coh_k,self.energy,self.search])
        self._launch(_energy_nodes,len(q),[q,self.rest,self.pred,self.mass,self.external_force,self.dt,self.substrate_area,self.substrate_normal,
            self.foundation_stiffness,self.adhesion_stiffness,self.adhesion_damage,self.energy,self.search])
        self._launch(_energy_contact,len(self.con_N),[q,self.con_ids,self.con_N,self.con_area,self.tool,self.contact_stiffness,self.energy,self.search])
        if self.contact is not None:self.contact.energy(q)

    def _mechanical_iteration(self):
        # _nonlinear_check assembled these exact terms and residuals for
        # the current q. Its norm and gate kernels only read the assembly.
        self._prepare_preconditioner()
        self.state.zero_()
        self._launch(_cg_copy,len(self.q),[self.rhs,self.r,self.dx]);self._precondition(self.r,self.z)
        self._launch(_cg_init,len(self.q),[self.r,self.z,self.p,self.state])
        self._launch(_cg_start,1,[self.state,self.atol])
        self.cg_count.zero_();self._launch(_loop_gate,1,[self.state,self.cg_count,self.cg_condition,self.pcg_iterations,False])
        if self.conditional_graph and self._capturing:wp.capture_while(self.cg_condition,self._cg_iteration)
        else:
            for _ in range(self.pcg_iterations):self._cg_iteration()
        self._launch(_search_begin,1,[self.search])
        if self.maximum_newton_step>0.:
            if self.trust_regularization:
                nodes=self.topology['node_ids'].shape[1]*3
                self._launch(_limit_deformation,len(self.q)//nodes,[self.dx,nodes,self.maximum_newton_step,self.search])
            else:self._launch(_limit_search_step,len(self.q),[self.dx,self.maximum_newton_step,self.search])
        self._launch(_search_slope,len(self.q),[self.gradient,self.dx,self.search])
        self._potential(self.q)
        self._launch(_search_base, 1, [self.energy, self.search, self.search_remaining, self.line_search_steps])
        if self.conditional_graph and self._capturing:
            wp.capture_while(self.search_remaining, self._search_iteration)
        else:
            for _ in range(self.line_search_steps):
                self._search_iteration()
        self._launch(_accept,len(self.q),[self.q,self.trial,self.search,self.failed_searches])

    def _search_iteration(self):
        self._launch(_trial, len(self.q), [self.q, self.dx, self.trial, self.search])
        self._potential(self.trial)
        self._launch(_choose, 1, [self.energy, self.search, self.search_remaining])

    def _cg_iteration(self):
        self._launch(_cg_reset,1,[self.state]);self._action()
        self._launch(_cg_dot,len(self.q),[self.p,self.Ap,self.state]);self._launch(_cg_alpha,1,[self.state,self.errors])
        self._launch(_cg_update,len(self.q),[self.dx,self.r,self.p,self.Ap,self.state])
        self._precondition(self.r,self.z,True);self._launch(_cg_rz,len(self.q),[self.r,self.z,self.state])
        self._launch(_cg_beta,1,[self.state,self.rtol,self.atol]);self._launch(_cg_direction,len(self.q),[self.z,self.p,self.state])
        self._launch(_loop_gate,1,[self.state,self.cg_count,self.cg_condition,self.pcg_iterations,True])

    def _nonlinear_check(self):
        self._terms();self._residual();self.nl_norm.zero_()
        self._launch(_norm2,len(self.q),[self.rhs,self.nl_norm])
        self._launch(_nonlinear_gate,1,[self.nl_norm,self.nl_count,self.nl_condition,self.nonlinear_iterations,self.nonlinear_tolerance])

    def _nonlinear_body(self):
        self._mechanical_iteration();self._launch(_count,1,[self.nl_count,self.nl_total]);self._nonlinear_check()

    def _solve_mechanics(self):
        self.nl_count.zero_();self._nonlinear_check()
        if self.conditional_graph and self._capturing:wp.capture_while(self.nl_condition,self._nonlinear_body)
        else:
            for _ in range(self.nonlinear_iterations):self._nonlinear_body()

    def _advance(self):
        self._launch(_begin,len(self.q),[self.q,self.v,self.old,self.pred,self.fixed,self.target,self.dt,self.damping])
        self.damage_increment.zero_();self.nl_total.zero_()
        for block in range(self.damage_rounds+1):
            # Every exit goes through _nonlinear_check. The resulting
            # cohesive opening, rotations and residual are up to date here.
            self._solve_mechanics()
            if block<self.damage_rounds:
                self._launch(_damage_cohesive,len(self.damage),[self.coh_delta,self.coh_normal,self.coh_elements,self.rotation,
                    self.coh_stiffness,self.coh_peak,self.coh_Gc,self.history,self.damage,self.damage_increment])
                self._launch(_damage_adhesion,len(self.q),[self.q,self.rest,self.substrate_area,self.substrate_normal,
                    self.adhesion_stiffness,self.adhesion_peak,self.adhesion_energy,self.adhesion_history,self.adhesion_damage])
        self._launch(_finish,len(self.q),[self.q,self.old,self.v,self.dt,self.errors])

    def set_step_size(self, dt):
        """Update the integration interval before the next graph launch."""
        if not math.isfinite(dt) or dt<=0.:
            raise ValueError('positive finite step size required')
        if dt!=self.dt:
            self.dt=float(dt)
            self._graph=None
            self._warm=False

    def step(self):
        if self.conditional_graph:
            if self._graph is None:
                # Load all physics modules, initialize BVHs and allocate the
                # persistent preconditioner before recording any time step.
                self._terms();self._residual();self._prepare_preconditioner()
                self._capturing=True
                try:
                    with wp.ScopedCapture(device=self.device) as capture:self._advance()
                    self._graph=capture.graph
                finally:self._capturing=False
            wp.capture_launch(self._graph);self._warm=True
        elif not self._warm:self._advance();self._warm=True
        else:
            if self._graph is None:
                self._capturing=True
                try:
                    with wp.ScopedCapture(device=self.device) as capture:self._advance()
                    self._graph=capture.graph
                finally:self._capturing=False
            wp.capture_launch(self._graph)
        self.time+=self.dt

    def reading(self):
        """Explicit host validation boundary; no task-success assertion."""
        q=self.q.numpy();jac=self.jacobian.numpy();damage=self.damage.numpy();rhs=self.rhs.numpy()
        error=int(self.errors.numpy()[0]);layers=self.topology['cohesive_layer'];per_layer=[]
        for k in range(len(self.topology['materials'])):
            values=damage[layers==k];per_layer.append(dict(layer=k,maximum_damage=float(values.max(initial=0.)),
                failed_points=int(np.sum(values>=1.-1e-6)),quadrature_points=len(values)))
        return dict(contact=self.contact.reading() if self.contact is not None else None,time_s=self.time,finite=bool(np.isfinite(q).all()),error_code=error,
            preconditioner=self.preconditioner,conditional_graph=self.conditional_graph,mechanical_iterations=int(self.nl_total.numpy()[0]),
            trust_regularization=self.trust_regularization,rigid_coarse=self.rigid_coarse,
            last_pcg_iterations=int(self.cg_count.numpy()[0]),nonlinear_target_n=self.nonlinear_tolerance,nodes=len(q),tetrahedra=len(self.tet),cohesive_quadrature_points=len(damage),
            minimum_jacobian=float(jac.min()),mass_kg=float(self.topology['mass'].sum()),
            residual_l2_n=float(np.linalg.norm(rhs)),residual_max_n=float(np.linalg.norm(rhs,axis=1).max()),
            failed_searches=int(self.failed_searches.numpy()[0]),pcg_last_residual_squared=float(self.state.numpy()[4]),
            last_line_search_fraction=float(self.search.numpy()[0]),
            maximum_damage=float(damage.max(initial=0.)),layers=per_layer,
            detached_substrate_nodes=int(np.sum(self.adhesion_damage.numpy()>=1.-1e-6)),
            maximum_damage_increment=float(self.damage_increment.numpy()[0]),
            limitations=['exploratory material/thickness','corotational linear elasticity','finite interface compliance',
                'sampled contact enabled; see contact diagnostics' if self.contact is not None else 'failed-interface reclosure and self collision disabled',
                'effective fixed substrate; no volumetric flesh'])
