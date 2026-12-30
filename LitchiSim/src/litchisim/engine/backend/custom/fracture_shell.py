"""Experimental fixed-capacity cohesive shell, with no selected crack seam.

All triangle corners are independent particles. Initially coincident corners
are coupled across EVERY internal edge; traction-driven damage can release
any of these interfaces. This is a mesh-constrained fracture discretization,
not a mesh-independent crack method or calibrated biological material.

The GPU loop uses colored XPBD constraints. Geometry/topology are prepared
once on the CPU. Snapshot/export and validation are explicit host boundaries.
The all-edge cohesive construction follows the general idea of Cirak, Ortiz
and Pandolfi (2005), https://www.csmlab.org/papers/cirakOrtizPandolfi2005.pdf ; this is a
different, distance/dihedral-based discretization, not their subdivision FEM.
"""
from copy import copy
from dataclasses import dataclass
import math
from typing import Any

import numpy as np
import warp as wp

from .device import cuda_device


@dataclass(frozen=True)
class FractureShellMaterial:
    thickness_m: float = .0005
    density_kg_m3: float = 1100.
    young_modulus_pa: float = 2.e6
    poisson_ratio: float = .3
    cohesive_stiffness_pa_m: float = 6.e9
    peak_traction_pa: float = 30000.
    fracture_energy_j_m2: float = 2.
    bending_scale: float = 1.

    def __post_init__(self):
        for name, value in vars(self).items():
            if not math.isfinite(value) or (name != 'poisson_ratio' and value <= 0):
                raise ValueError('shell material requires positive finite SI coefficients')
        if not -1 < self.poisson_ratio < .5:
            raise ValueError('Poisson ratio must be between -1 and .5')
        if self.failure_opening_m <= self.elastic_opening_m:
            raise ValueError('failure opening must exceed elastic opening')

    @property
    def elastic_opening_m(self):
        return self.peak_traction_pa/self.cohesive_stiffness_pa_m

    @property
    def failure_opening_m(self):
        return 2*self.fracture_energy_j_m2/self.peak_traction_pa


def cohesive_damage(opening, delta0, deltaf):
    """NumPy bilinear damage for scalar or array openings. Warp uses _damage_value."""
    x=np.asarray(opening,dtype=np.float64)
    return np.where(x<=delta0,0.,np.clip(deltaf*(x-delta0)/np.maximum(x*(deltaf-delta0),1e-30),0.,1.))


def shell_topology(vertices, faces, material):
    vertices=np.asarray(vertices,dtype=np.float64);faces=np.asarray(faces,dtype=np.int32)
    if (vertices.ndim!=2 or vertices.shape[1]!=3 or faces.ndim!=2 or faces.shape[1]!=3
            or not len(faces) or not np.isfinite(vertices).all() or faces.min()<0 or faces.max()>=len(vertices)):
        raise ValueError('shell needs finite indexed triangles')
    triangle=vertices[faces]
    areas=np.linalg.norm(np.cross(triangle[:,1]-triangle[:,0],triangle[:,2]-triangle[:,0]),axis=1)*.5
    if np.any(areas<=1e-15):raise ValueError('degenerate shell triangle')
    incidence={}
    for face,ids in enumerate(faces):
        for i,j in ((0,1),(1,2),(2,0)):
            a,b=map(int,(ids[i],ids[j]));key=tuple(sorted((a,b)))
            incidence.setdefault(key,[]).append((face,a,b))
    if any(len(rows)!=2 or rows[0][1:]!=rows[1][1:][::-1] for rows in incidence.values()):
        raise ValueError('prototype requires a closed consistently oriented manifold shell')
    corner_ids=faces.ravel();corners=vertices[corner_ids]
    edge_faces=[];pairs=[];edge_lengths=[];rest_angles=[];normal_sign=[];colors=[];face_colors=[set() for _ in faces]
    for (a,b),rows in sorted(incidence.items()):
        left,right=rows[0][0],rows[1][0]
        local=[]
        for face in (left,right):
            local.append([3*face+int(np.flatnonzero(faces[face]==v)[0]) for v in (a,b)])
        pairs.extend([[local[0][0],local[1][0]],[local[0][1],local[1][1]]])
        edge_faces.append([left,right]);edge_lengths.append(np.linalg.norm(vertices[b]-vertices[a]))
        normals=[np.cross(t[1]-t[0],t[2]-t[0]) for t in triangle[[left,right]]]
        normals=[n/np.linalg.norm(n) for n in normals]
        rest_angles.append(np.arccos(np.clip(np.dot(*normals),-1,1)))
        n=np.cross(vertices[b]-vertices[a],normals[0]+normals[1])
        normal_sign.append(1. if np.dot(n,triangle[right].mean(0)-triangle[left].mean(0))>=0 else -1.)
        used=face_colors[left]|face_colors[right];color=next(c for c in range(8) if c not in used)
        face_colors[left].add(color);face_colors[right].add(color);colors.append(color)
    original_pairs=[]
    for identity in np.unique(corner_ids):
        ids=np.flatnonzero(corner_ids==identity)
        original_pairs.extend((int(a),int(b)) for i,a in enumerate(ids) for b in ids[i+1:])
    lengths=np.linalg.norm(triangle[:,[1,2,0]]-triangle[:,[0,1,2]],axis=2)
    mass=np.repeat(areas*material.thickness_m*material.density_kg_m3/3,3)
    return dict(vertices=vertices,faces=faces,corners=corners.astype(np.float32),original_ids=corner_ids,
        areas=areas,mass=mass,lengths=lengths,edge_faces=np.asarray(edge_faces,np.int32),
        pairs=np.asarray(pairs,np.int32),edge_lengths=np.asarray(edge_lengths),
        rest_angles=np.asarray(rest_angles),normal_sign=np.asarray(normal_sign),
        colors=tuple(np.flatnonzero(np.asarray(colors)==c).astype(np.int32) for c in range(max(colors)+1)),
        original_pairs=np.asarray(original_pairs,np.int32))


@wp.kernel
def _predict(q_rows: wp.array2d[wp.vec3],v_rows: wp.array2d[wp.vec3],old_rows: wp.array2d[wp.vec3],
             inverse_mass:wp.array[float],force_rows: wp.array2d[wp.vec3],dt:float,gravity:wp.vec3,damping:float):
    world, lane = wp.tid()
    q = q_rows[world]
    v = v_rows[world]
    old = old_rows[world]
    force = force_rows[world]
    i=lane;old[i]=q[i]
    if inverse_mass[i]>0.:
        v[i]=(v[i]+dt*(gravity+inverse_mass[i]*force[i]))*wp.exp(-damping*dt);q[i]=q[i]+dt*v[i]
    else:v[i]=wp.vec3(0.)


@wp.kernel
def _triangles(q_rows: wp.array2d[wp.vec3],w:wp.array[float],lengths:wp.array[wp.vec3],
               stiffness:wp.array[wp.vec3],lambdas_rows: wp.array2d[wp.vec3],dt:float):
    world, lane = wp.tid()
    q = q_rows[world]
    lambdas = lambdas_rows[world]
    face=lane;lam=lambdas[face]
    for edge in range(3):
        i=3*face+edge;j=3*face+(edge+1)%3
        delta=q[j]-q[i];length=wp.length(delta)
        alpha=1.0/(stiffness[face][edge]*dt*dt)
        dl=(-(length-lengths[face][edge])-alpha*lam[edge])/(w[i]+w[j]+alpha)
        normal=delta/wp.max(length,1e-12)
        q[i]=q[i]-w[i]*dl*normal;q[j]=q[j]+w[j]*dl*normal
        lam[edge]=lam[edge]+dl
    lambdas[face]=lam


@wp.kernel
def _cohesive(q_rows: wp.array2d[wp.vec3],w:wp.array[float],pairs:wp.array[wp.vec2i],
              rows:wp.array[int],areas:wp.array[float],damage_rows: wp.array2d[float],
              stiffness:float,lambdas_rows: wp.array2d[wp.vec3],dt:float):
    world, lane = wp.tid()
    q = q_rows[world]
    damage = damage_rows[world]
    lambdas = lambdas_rows[world]
    edge=rows[lane]
    for sample in range(2):
        k=2*edge+sample
        if damage[k]<.999999:
            ids=pairs[k];a=ids[0];b=ids[1]
            alpha=1.0/(stiffness*areas[k]*wp.max(1.0-damage[k],1e-6)*dt*dt)
            dl=(-(q[b]-q[a])-alpha*lambdas[k])/(w[a]+w[b]+alpha)
            q[a]=q[a]-w[a]*dl;q[b]=q[b]+w[b]*dl;lambdas[k]=lambdas[k]+dl


@wp.func
def _unit(x:wp.vec3):
    return x/wp.max(wp.length(x),1e-12)


@wp.kernel
def _hinges(q_rows: wp.array2d[wp.vec3],w:wp.array[float],rows:wp.array[int],edge_faces:wp.array[wp.vec2i],
            rest:wp.array[float],ke:wp.array[float],damage_rows: wp.array2d[float],lambdas_rows: wp.array2d[float],dt:float):
    world, lane = wp.tid()
    q = q_rows[world]
    damage = damage_rows[world]
    lambdas = lambdas_rows[world]
    edge=rows[lane];factor=1.0-.5*(damage[2*edge]+damage[2*edge+1])
    if factor<1e-6:return
    ids=edge_faces[edge];a=3*ids[0];b=3*ids[1]
    u=q[a+1]-q[a];v=q[a+2]-q[a];s=q[b+1]-q[b];t=q[b+2]-q[b]
    N=wp.cross(u,v);M=wp.cross(s,t);nl=wp.length(N);ml=wp.length(M)
    if nl<1e-12 or ml<1e-12:return
    n=N/nl;m=M/ml;c=wp.clamp(wp.dot(n,m),-.999999, .999999)
    scale=-1.0/wp.sqrt(wp.max(1.0-c*c,1e-6))
    gn=scale*(m-c*n)/nl;gm=scale*(n-c*m)/ml
    g1=wp.cross(v,gn);g2=wp.cross(gn,u);g0=-g1-g2
    h1=wp.cross(t,gm);h2=wp.cross(gm,s);h0=-h1-h2
    alpha=1.0/(ke[edge]*factor*dt*dt)
    denom=alpha+w[a]*wp.dot(g0,g0)+w[a+1]*wp.dot(g1,g1)+w[a+2]*wp.dot(g2,g2)
    denom=denom+w[b]*wp.dot(h0,h0)+w[b+1]*wp.dot(h1,h1)+w[b+2]*wp.dot(h2,h2)
    dl=(-(wp.acos(c)-rest[edge])-alpha*lambdas[edge])/wp.max(denom,1e-20)
    q[a]=q[a]+w[a]*dl*g0;q[a+1]=q[a+1]+w[a+1]*dl*g1;q[a+2]=q[a+2]+w[a+2]*dl*g2
    q[b]=q[b]+w[b]*dl*h0;q[b+1]=q[b+1]+w[b+1]*dl*h1;q[b+2]=q[b+2]+w[b+2]*dl*h2
    lambdas[edge]=lambdas[edge]+dl


@wp.func
def _damage_value(x:float,d0:float,df:float):
    result=float(0.)
    if x>d0:result=wp.clamp(df*(x-d0)/wp.max(x*(df-d0),1e-20),0.,1.)
    return result


@wp.func
def _threshold(value: float, edge: int):
    return value


@wp.func
def _threshold(value: wp.array[float], edge: int):
    return value[edge]


@wp.kernel
def _fracture(q:wp.array[wp.vec3],pairs:wp.array[wp.vec2i],edge_faces:wp.array[wp.vec2i],
              sign:wp.array[float],history:wp.array[float],damage:wp.array[float],
              d0:float,df:float):
    k=wp.tid();edge=k//2;ids=pairs[k];faces=edge_faces[edge]
    a=3*faces[0];b=3*faces[1]
    normal=_unit(wp.cross(q[a+1]-q[a],q[a+2]-q[a])+wp.cross(q[b+1]-q[b],q[b+2]-q[b]))
    edge_a=pairs[2*edge];edge_b=pairs[2*edge+1]
    tangent=_unit(q[edge_b[0]]+q[edge_b[1]]-q[edge_a[0]]-q[edge_a[1]])
    across=sign[edge]*_unit(wp.cross(tangent,normal))
    delta=q[ids[1]]-q[ids[0]];opening=wp.dot(delta,across)
    shear=delta-opening*across
    x=wp.sqrt(wp.max(opening,0.)*wp.max(opening,0.)+.5*wp.dot(shear,shear))
    history[k]=wp.max(history[k],x);damage[k]=wp.max(damage[k],_damage_value(history[k],d0,df))


def directional_thresholds(topology, material, fiber_directions, strength_ratio, energy_ratio):
    """Sample the local strength and fracture work at each edge, then apply the fiber angle."""
    fibers = np.asarray(fiber_directions, dtype=float)
    if fibers.shape != (len(topology['faces']), 3) or not np.isfinite(fibers).all():
        raise ValueError('one finite tangent per face required')
    norm = np.linalg.norm(fibers, axis=1)
    if np.any(norm < 1e-10):
        raise ValueError("nonzero fiber directions required")

    def edge_ratio(value):
        values = np.asarray(value, dtype=float)
        if not np.isfinite(values).all() or np.any(values <= 0):
            raise ValueError("directional ratios must be positive and finite")
        if values.ndim == 0:
            return float(values)
        if values.shape != (len(topology["vertices"]),):
            raise ValueError("expected a scalar or one directional ratio per material vertex")
        endpoints = topology["original_ids"][topology["pairs"][:, 0]].reshape(-1, 2)
        return values[endpoints].mean(axis=1)

    strength_ratio = edge_ratio(strength_ratio)
    energy_ratio = edge_ratio(energy_ratio)
    endpoints = topology['pairs'][::2, 0], topology['pairs'][1::2, 0]
    direction = (topology['corners'][endpoints[1]] - topology['corners'][endpoints[0]]) / topology['edge_lengths'][:, None]
    alignment = np.einsum('ei,efi->ef', direction, (fibers / norm[:, None])[topology['edge_faces']])
    transverse = np.clip(1. - np.mean(alignment**2, axis=1), 0., 1.)
    peak = material.peak_traction_pa * (1. + (strength_ratio - 1.) * transverse)
    energy = material.fracture_energy_j_m2 * (1. + (energy_ratio - 1.) * transverse)
    d0, df = peak / material.cohesive_stiffness_pa_m, 2. * energy / peak
    if np.any(df <= d0):
        raise ValueError('directional failure must follow peak traction on every edge')
    return d0, df


@wp.kernel
def _fracture_from_traction(q_rows: wp.array2d[wp.vec3],pairs:wp.array[wp.vec2i],edge_faces:wp.array[wp.vec2i],
              sign:wp.array[float],areas:wp.array[float],lambdas_rows: wp.array2d[wp.vec3],
              hinge_lambda_rows: wp.array2d[float],edge_lengths:wp.array[float],edge_damage_rows: wp.array2d[float],thickness:float,
              stiffness:float,dt:float,history_rows: wp.array2d[float],damage_rows: wp.array2d[float],d0:Any,df:Any):
    world, lane = wp.tid()
    q = q_rows[world]
    lambdas = lambdas_rows[world]
    hinge_lambda = hinge_lambda_rows[world]
    edge_damage = edge_damage_rows[world]
    history = history_rows[world]
    damage = damage_rows[world]
    k=lane
    if damage[k]>=.999999:return
    edge=k//2;faces=edge_faces[edge];a=3*faces[0];b=3*faces[1]
    normal=_unit(wp.cross(q[a+1]-q[a],q[a+2]-q[a])+wp.cross(q[b+1]-q[b],q[b+2]-q[b]))
    edge_a=pairs[2*edge];edge_b=pairs[2*edge+1]
    tangent=_unit(q[edge_b[0]]+q[edge_b[1]]-q[edge_a[0]]-q[edge_a[1]])
    across=sign[edge]*_unit(wp.cross(tangent,normal))
    # Each cohesive projection solves C + alpha*lambda = 0. Recover its
    # elastic opening from the solved reaction, rather than sampling a gap
    # introduced by the last contact/grip projection before convergence.
    # At equilibrium this is exactly the geometric opening used above.
    traction=-lambdas[k]/(areas[k]*dt*dt)
    normal_traction=wp.dot(traction,across);shear=traction-normal_traction*across
    # The midsurface force alone cannot detect bending fracture. For an edge
    # strip of width L and thickness h, the solved hinge moment produces
    # extreme-fibre stress 6*M/(L*h^2). One of the two shell surfaces is in
    # tension for either moment sign. This is a strip-stress approximation,
    # not through-thickness cohesive quadrature or subdivision shell FEM.
    # Immutable prior-step mean: the two endpoint threads must not read each
    # other's damage while writing their own new values in this launch.
    remaining=wp.max(1.-edge_damage[edge],1e-6)
    bending=6.*wp.abs(hinge_lambda[edge])*(1.-damage[k])/(dt*dt*edge_lengths[edge]*thickness*thickness*remaining)
    tension=wp.max(normal_traction+bending,0.)
    effective=wp.sqrt(tension*tension+.5*wp.dot(shear,shear))
    x=effective/(stiffness*wp.max(1.-damage[k],1e-6))
    history[k]=wp.max(history[k],x);damage[k]=wp.max(damage[k],_damage_value(history[k],_threshold(d0,edge),_threshold(df,edge)))


@wp.kernel
def _edge_envelope(damage_rows: wp.array2d[float],history_rows: wp.array2d[float]):
    world, lane = wp.tid()
    damage = damage_rows[world]
    history = history_rows[world]
    edge=lane;a=2*edge;b=a+1
    peak=wp.max(history[a],history[b])
    d=wp.max(damage[a],damage[b])
    history[a]=peak;history[b]=peak;damage[a]=d;damage[b]=d


@wp.kernel
def _bending_release(damage_rows: wp.array2d[float],previous_rows: wp.array2d[float],ke:wp.array[float],
                     lambdas_rows: wp.array2d[float],dt:float,work_rows: wp.array2d[float]):
    world, lane = wp.tid()
    damage = damage_rows[world]
    previous = previous_rows[world]
    lambdas = lambdas_rows[world]
    work = work_rows[world]
    edge=lane;old=previous[edge];new=.5*(damage[2*edge]+damage[2*edge+1])
    if new>old and old<.999999:
        moment=lambdas[edge]/(dt*dt)
        elastic_angle=moment/(ke[edge]*wp.max(1.-old,1e-6))
        work[edge]=work[edge]+.5*ke[edge]*elastic_angle*elastic_angle*(new-old)
    previous[edge]=new


@wp.kernel
def _finish(q_rows: wp.array2d[wp.vec3],old_rows: wp.array2d[wp.vec3],v_rows: wp.array2d[wp.vec3],dt:float,error_rows: wp.array2d[int]):
    world, lane = wp.tid()
    q = q_rows[world]
    old = old_rows[world]
    v = v_rows[world]
    error = error_rows[world]
    i=lane;v[i]=(q[i]-old[i])/dt
    if not wp.isfinite(wp.length(q[i])) or not wp.isfinite(wp.length(v[i])):wp.atomic_max(error,0,1)


@wp.kernel
def _mesh_planes(points_rows: wp.array2d[wp.vec3], pose_rows: wp.array2d[wp.transform], mesh: wp.uint64,
                 surface_rows: wp.array2d[wp.vec3], normals_rows: wp.array2d[wp.vec3]):
    world, lane = wp.tid()
    points = points_rows[world]
    pose = pose_rows[world]
    surface = surface_rows[world]
    normals = normals_rows[world]
    i = lane
    local = wp.transform_point(wp.transform_inverse(pose[0]), points[i])
    hit = wp.mesh_query_point_sign_normal(mesh, local, 1.e6)
    closest = wp.mesh_eval_position(mesh, hit.face, hit.u, hit.v)
    surface[i] = wp.transform_point(pose[0], closest)
    delta = local - closest
    normal = _unit(delta) * hit.sign
    if wp.length(delta) < 1.e-8:
        normal = wp.mesh_eval_face_normal(mesh, hit.face)
    normals[i] = wp.transform_vector(pose[0], normal)


@wp.kernel
def _contact(q_rows: wp.array2d[wp.vec3],w:wp.array[float],area:wp.array[float],
             rest:wp.array[wp.vec3],center:wp.vec3,radii:wp.vec3,core_pose_rows: wp.array2d[wp.transform],skin:float,floor_z:float,
             flesh_modulus:float,interface_k:float,interface_d0:float,interface_df:float,
             ihistory_rows: wp.array2d[float],idamage_rows: wp.array2d[float],foundation_lambda_rows: wp.array2d[float],
             interface_lambda_rows: wp.array2d[wp.vec3],pad_lambda_rows: wp.array2d[float],preload_rows: wp.array2d[float],
             tool_rows: wp.array2d[wp.vec3],tool_rotation_rows: wp.array2d[wp.quat],phase_rows: wp.array2d[int],tool_radii:wp.array[float],
             captured_rows: wp.array2d[int],owner_rows: wp.array2d[int],offset_rows: wp.array2d[wp.vec3],grip_count_rows: wp.array2d[int],
             dt:float,statistics_rows: wp.array2d[float],shear_ratio:float,use_mesh:int,mesh_points_rows: wp.array2d[wp.vec3],
             mesh_normals_rows: wp.array2d[wp.vec3],rest_normals:wp.array[wp.vec3],bond_weight:wp.array[float],
             core_clearance:wp.array[float]):
    world, lane = wp.tid()
    q = q_rows[world]
    core_pose = core_pose_rows[world]
    ihistory = ihistory_rows[world]
    idamage = idamage_rows[world]
    foundation_lambda = foundation_lambda_rows[world]
    interface_lambda = interface_lambda_rows[world]
    pad_lambda = pad_lambda_rows[world]
    preload = preload_rows[world]
    tool = tool_rows[world]
    tool_rotation = tool_rotation_rows[world]
    phase = phase_rows[world]
    captured = captured_rows[world]
    owner = owner_rows[world]
    offset = offset_rows[world]
    grip_count = grip_count_rows[world]
    statistics = statistics_rows[world]
    mesh_points = mesh_points_rows[world]
    mesh_normals = mesh_normals_rows[world]
    i=lane;point=q[i]
    # A compliant normal foundation anchored to the seed fixture. It is NOT
    # a volumetric flesh FEM and has no lateral material coupling or inertia.
    pose=core_pose[0];reference=wp.transform_point(pose,rest[i]);world_center=wp.transform_point(pose,center)
    local=wp.transform_point(wp.transform_inverse(pose),point)-center
    scaled=wp.cw_div(local,radii);length=wp.length(scaled)
    gradient=wp.cw_div(scaled,radii);normal=wp.transform_vector(pose,_unit(gradient))
    # Rest-matched radial foundation: arbitrary closed source geometry starts
    # stress free, and the live core pose can follow a supporting robot hand.
    reference_level=wp.length(wp.cw_div(rest[i]-center,radii))
    depth=(reference_level-length)*length/wp.max(wp.length(gradient),1e-12)
    radial=_unit(reference-world_center)
    if use_mesh:
        radial=wp.transform_vector(pose,rest_normals[i])
        normal=mesh_normals[i]
        depth=core_clearance[i]-wp.dot(point-mesh_points[i],normal)
    if flesh_modulus>0. and (depth>0. or foundation_lambda[i]>0.):
        alpha=wp.min(radii[0],wp.min(radii[1],radii[2]))/(flesh_modulus*area[i]*dt*dt)
        dl=(depth-alpha*foundation_lambda[i])/(w[i]+alpha)
        next_lambda=wp.max(foundation_lambda[i]+dl,0.)
        point=point+normal*w[i]*(next_lambda-foundation_lambda[i]);foundation_lambda[i]=next_lambda
        wp.atomic_max(statistics,0,depth)
    delta=point-reference;opening=wp.max(wp.dot(delta,radial),0.)
    shear=delta-wp.dot(delta,radial)*radial
    x=wp.sqrt(opening*opening+.1*wp.dot(shear,shear))
    ihistory[i]=wp.max(ihistory[i],x);idamage[i]=wp.max(idamage[i],_damage_value(ihistory[i],interface_d0,interface_df))
    if interface_k*bond_weight[i]>0. and idamage[i]<.999999:
        alpha=1.0/(interface_k*bond_weight[i]*area[i]*wp.max(1.0-idamage[i],1e-6)*dt*dt)
        # Unilateral normal adhesion; compression belongs to flesh contact.
        correction=opening*radial+shear_ratio*shear
        adhesive_dl=(-correction-alpha*interface_lambda[i])/(w[i]+alpha)
        point=point+w[i]*adhesive_dl;interface_lambda[i]=interface_lambda[i]+adhesive_dl
    for pad in range(tool.shape[0]):
        tool_radius=tool_radii[pad]
        index=pad*q.shape[0]+i
        gap=point-tool[pad];distance=wp.length(gap);penetration=tool_radius+skin-distance
        if (penetration>0. or pad_lambda[index]>0.) and phase[pad]<3:
            normal=_unit(gap)
            alpha=1./(1.e5*dt*dt)
            dl=(penetration-alpha*pad_lambda[index])/(w[i]+alpha)
            cap=preload[pad]*area[i]/(3.14159265359*tool_radius*tool_radius)*dt*dt
            next_lambda=wp.clamp(pad_lambda[index]+dl,0.,cap)
            point=point+normal*w[i]*(next_lambda-pad_lambda[index]);pad_lambda[index]=next_lambda
            if phase[pad]==1 and captured[i]==0 and pad_lambda[index]>0.:
                captured[i]=1;owner[i]=pad
                offset[i]=wp.transform_point(wp.transform_inverse(wp.transform(tool[pad],tool_rotation[pad])),point)
                wp.atomic_add(grip_count,pad,1)
    if captured[i]==1 and phase[owner[i]]>=3:captured[i]=3
    if point[2]<skin+floor_z:point[2]=skin+floor_z
    q[i]=point


@wp.kernel
def _reset_tool_patch(pad:int,owner_rows: wp.array2d[int],captured_rows: wp.array2d[int],count_rows: wp.array2d[int]):
    world, lane = wp.tid()
    owner = owner_rows[world]
    captured = captured_rows[world]
    count = count_rows[world]
    i=lane
    if owner[i]==pad:
        captured[i]=0
    if i==0:
        count[pad]=0


@wp.kernel
def _grip(q_rows: wp.array2d[wp.vec3],w:wp.array[float],tool_rows: wp.array2d[wp.vec3],rotation_rows: wp.array2d[wp.quat],phase_rows: wp.array2d[int],
          preload_rows: wp.array2d[float],grip_k:float,grip_mu:float,escape:float,
          captured_rows: wp.array2d[int],owner_rows: wp.array2d[int],offset_rows: wp.array2d[wp.vec3],count_rows: wp.array2d[int],
          lambdas_rows: wp.array2d[wp.vec3],dt:float):
    world, lane = wp.tid()
    q = q_rows[world]
    tool = tool_rows[world]
    rotation = rotation_rows[world]
    phase = phase_rows[world]
    preload = preload_rows[world]
    captured = captured_rows[world]
    owner = owner_rows[world]
    offset = offset_rows[world]
    count = count_rows[world]
    lambdas = lambdas_rows[world]
    # A separate launch is a global barrier after contact acquisition. Every
    # particle uses the completed patch count, so the force cap cannot depend
    # on which GPU thread happened to capture first.
    i=lane
    pad=owner[i]
    if captured[i]==1 and phase[pad]<3:
        target=wp.transform_point(wp.transform(tool[pad],rotation[pad]),offset[i]);alpha=1.0/(grip_k*dt*dt)
        dl=(-(q[i]-target)-alpha*lambdas[i])/(w[i]+alpha)
        proposed=lambdas[i]+dl;cap=grip_mu*preload[pad]*dt*dt/float(wp.max(count[pad],1))
        proposed=proposed*wp.min(1.,cap/wp.max(wp.length(proposed),1e-20))
        q[i]=q[i]+w[i]*(proposed-lambdas[i]);lambdas[i]=proposed
        if wp.length(q[i]-target)>escape:captured[i]=2


@wp.func
def _contact_cell(p: wp.vec3, radius: float):
    # Slight padding at cell faces. The geometric test uses the true diameter.
    v = p / (2.0002 * radius)
    return wp.vec3i(int(wp.floor(v[0])), int(wp.floor(v[1])), int(wp.floor(v[2])))


@wp.func
def _contact_key(world: int, cell: wp.vec3i, side: int):
    # Wrap spatial coordinates within each world's disjoint range of keys.
    mask = side - 1
    return ((world * side + (cell[2] & mask)) * side + (cell[1] & mask)) * side + (cell[0] & mask)


@wp.kernel(enable_backward=False)
def _contact_keys(q: wp.array2d[wp.vec3], radius: float, side: int,
                  keys: wp.array[int], ids: wp.array[int]):
    world, i = wp.tid()
    slot = world * q.shape[1] + i
    keys[slot] = _contact_key(world, _contact_cell(q[world, i], radius), side)
    ids[slot] = i


@wp.kernel(enable_backward=False)
def _contact_ranges(keys: wp.array[int], n: int, bounds: wp.array2d[int]):
    i = wp.tid()
    key = keys[i]
    if i == 0 or keys[i - 1] != key:
        bounds[key, 0] = i
    if i == n - 1 or keys[i + 1] != key:
        bounds[key, 1] = i + 1


@wp.kernel(enable_backward=False)
def _self_contact(q_rows: wp.array2d[wp.vec3], w: wp.array[float], original: wp.array[int],
                  rest: wp.array[wp.vec3], ids: wp.array[int], bounds: wp.array2d[int],
                  side: int, radius: float, correction_rows: wp.array2d[wp.vec3]):
    world, i = wp.tid()
    q = q_rows[world]
    p = q[i]
    cell = _contact_cell(p, radius)
    delta = wp.vec3(0.)
    count = float(0.)
    for neighbor in range(27):
        offset = wp.vec3i(neighbor % 3 - 1, neighbor // 3 % 3 - 1, neighbor // 9 - 1)
        key = _contact_key(world, cell + offset, side)
        for slot in range(bounds[key, 0], bounds[key, 1]):
            j = ids[slot]
            if j != i and j // 3 != i // 3 and original[i] != original[j]:
                diff = p - q[j]
                length = wp.length(diff)
                target = wp.min(2. * radius, wp.length(rest[i] - rest[j]))
                if length > 1.e-9 and length < target:
                    delta = delta + w[i] / (w[i] + w[j]) * (target - length) / length * diff
                    count = count + 1.
    correction_rows[world, i] = delta / wp.max(count, 1.)


@wp.kernel(enable_backward=False)
def _same_vertex_contact(q_rows: wp.array2d[wp.vec3], w: wp.array[float],
                         start: wp.array[int], neighbors: wp.array[wp.vec2i],
                         ready: wp.array2d[int], radius: float, correction: wp.array2d[wp.vec3]):
    world, i = wp.tid()
    result = correction[world, i]
    # Each corner accumulates its own half of each pair in fixed rest
    # order. Atomic floating-point updates can otherwise seed new cracks.
    for lane in range(start[i], start[i + 1]):
        pair = neighbors[lane]
        j = pair[0]
        k = pair[1]
        delta = q_rows[world, j] - q_rows[world, i]
        length = wp.length(delta)
        if length > 2.2 * radius:
            # Once opened, a seam can collide when it closes. Both
            # endpoints take this branch together. Only one owns the flag.
            if i < j:
                ready[world, k] = 1
        elif length < 2.0 * radius and length > 1.e-9:
            if ready[world, k] == 1:
                shift = (2.0 * radius - length) / length * delta / (w[i] + w[j])
                result = result - 0.25 * w[i] * shift
    correction[world, i] = result


@wp.kernel
def _apply_contact(q_rows: wp.array2d[wp.vec3],correction_rows: wp.array2d[wp.vec3]):
    world, lane = wp.tid()
    q = q_rows[world]
    correction = correction_rows[world]
    i=lane;q[i]=q[i]+correction[i]


@wp.kernel
def _repeat_row(first: wp.array(dtype=Any), result: wp.array2d(dtype=Any)):
    world, index = wp.tid()
    result[world, index] = first[index]


class _ShellRows:
    """World-major mutable buffers. Geometry and coefficients stay shared."""

    fields = (
        "q", "old", "v", "external_force", "core_pose", "tool", "tool_rotation", "phase", "preload",
        "mesh_points", "mesh_normals", "damage", "history", "interface_damage", "interface_history",
        "triangle_lambda", "weld_lambda", "hinge_lambda", "previous_edge_damage", "bending_damage_release",
        "captured", "offset", "grip_owner", "grip_count", "grip_lambda", "foundation_lambda",
        "interface_lambda", "pad_lambda", "statistics", "error", "contact_ready", "correction",
    )

    def __init__(self, shell, worlds):
        self.initial = {k: getattr(shell, k) for k in self.fields}
        # Count actual elements before allocating the batch. This lower
        # bound excludes grid scratch and caller-owned diagnostic buffers.
        self.state_bytes = sum(a.capacity for a in self.initial.values())
        needed = worlds * self.state_bytes
        available = shell.device.free_memory
        if needed > available:
            raise MemoryError(f"{worlds} shells need at least {needed} bytes of mutable state, "
                              f"only {available} bytes free before grid allocation")
        for key, a in self.initial.items():
            rows = wp.empty((worlds, len(a)), dtype=a.dtype, device=shell.device)
            setattr(self, key, rows)
        self.reset()
        self.bind(shell, 0)

    def reset(self):
        for key, first in self.initial.items():
            if len(first):
                rows = getattr(self, key)
                wp.launch(_repeat_row, rows.shape, inputs=[first, rows], device=first.device)

    def bind(self, shell, world):
        for name in self.fields:
            rows = getattr(self, name)
            if rows.shape[1]:
                setattr(shell, name, rows[world:world + 1].flatten())

class DeviceFractureShell:
    """GPU shell integration with caller-owned live tool command arrays.

``phase``: 0 approach, 1 contact capture, 2 pull, 3 release.
``preload`` is a live one-float device command for the effective gripper's
prescribed normal load; callers must supply finite nonnegative values. Its retained
contact patch is acquired from actual indenter contact, never supplied IDs.
The fixture is an effective finite-grip model, not an articulated fingernail.
``external_force`` stores a live world force per triangle corner in newtons.
Velocity damping is mass-proportional and expressed in inverse seconds in the simulation frame.
Optional material_scales are positive nodal multipliers for membrane stiffness,
flexural rigidity, peak strength, fracture energy and adhesive stiffness. Faces
and edges use means of their rest vertices. Adhesion scales change traction per
unit bonded area independently of the initial coverage supplied by bond_weights.
Zero inverse mass fixes a corner. Setting both foundation and adhesion
coefficients to zero permits independent shell load/unload validation.
"""
    def __init__(self,vertices,faces,*,material=None,device='cuda:0',dt=1/240,
                 substeps=12,iterations=12,center=(0,0,.03),flesh_radii=(.0155,.0145,.0165),
                 preload_n=.8,gravity=(0,0,-9.81),self_contact=True,tool_count=1,
                 tool_radius_m=.003,floor_z_m=0.,foundation_modulus_pa=1.e6,adhesion_stiffness_pa_m=5.e6,tool_radii_m=None,
                 fiber_directions=None,cross_fiber_strength_ratio=1.,cross_fiber_energy_ratio=1.,fiber_stretch_ratio=1.,reinforcement=None,
                 core_mesh=None,bond_weights=None,interface_openings_m=(.0002,.001),
                 grip_stiffness_n_m=6000.,escape_distance_m=.004,interface_shear_ratio=.1,couple_edge_samples=False,
                 core_clearance_m=None, added_areal_mass_kg_m2=None, velocity_damping_s_inv=8., material_scales=None, num_envs=1):
        if not math.isfinite(dt) or dt<=0 or type(substeps)!=int or substeps<1 or type(iterations)!=int or iterations<1:
            raise ValueError('positive dt and integer solve budgets required')
        self.velocity_damping_s_inv = float(velocity_damping_s_inv)
        if not math.isfinite(self.velocity_damping_s_inv) or self.velocity_damping_s_inv < 0.:
            raise ValueError("velocity damping must be finite and nonnegative")
        self.couple_edge_samples=bool(couple_edge_samples)
        self.interface_shear=float(interface_shear_ratio)
        if not 0. < self.interface_shear <= 1.:
            raise ValueError('interface shear ratio must be in (0,1]')
        self.material=material or FractureShellMaterial();self.topology=shell_topology(vertices,faces,self.material)
        if type(num_envs) is not int or num_envs < 1:
            raise ValueError("num_envs must be a positive integer")
        self.num_envs = num_envs
        self.device = cuda_device(device)
        self.dt=float(dt);self.substeps=substeps;self.iterations=iterations
        self.center=wp.vec3(*center);self.flesh_radii=wp.vec3(*flesh_radii)
        if any(not math.isfinite(x) or x<=0 for x in flesh_radii) or not math.isfinite(preload_n) or preload_n<0:
            raise ValueError('positive flesh radii and nonnegative finite preload required')
        self.preload_n=float(preload_n);self.gravity=wp.vec3(*gravity);self.self_contact=bool(self_contact)
        if type(tool_count)!=int or tool_count<1 or not math.isfinite(tool_radius_m) or tool_radius_m<=0 or not math.isfinite(floor_z_m):
            raise ValueError('positive tool count/radius and finite floor height required')
        self.tool_radius=float(tool_radius_m);self.floor_z=float(floor_z_m)
        radii=np.full(tool_count,tool_radius_m) if tool_radii_m is None else np.asarray(tool_radii_m,dtype=float)
        if radii.shape!=(tool_count,) or not np.isfinite(radii).all() or np.any(radii<=0.):
            raise ValueError('one positive finite radius per tool required')
        self.tool_radii=wp.array(radii,dtype=float,device=self.device)
        if any(not math.isfinite(x) or x<0. for x in (foundation_modulus_pa,adhesion_stiffness_pa_m)):
            raise ValueError('foundation and adhesion coefficients must be finite and nonnegative')
        self.foundation_modulus=float(foundation_modulus_pa);self.adhesion_stiffness=float(adhesion_stiffness_pa_m)
        self.preload=wp.full(tool_count,float(preload_n),dtype=float,device=self.device)
        self.core_pose=wp.array([[0.,0.,0.,0.,0.,0.,1.]],dtype=wp.transform,device=self.device)
        t=self.topology;m=self.material
        def array(x,dtype):return wp.array(np.asarray(x),dtype=dtype,device=self.device)
        def vertex_field(values, name):
            values = np.asarray(values, dtype=float)
            if values.shape != (len(vertices),) or not np.isfinite(values).all() or np.any(values < 0.):
                raise ValueError(f"{name} requires one finite nonnegative value per material vertex")
            return values[t["original_ids"]]

        if added_areal_mass_kg_m2 is not None:
            areal_mass = vertex_field(added_areal_mass_kg_m2, "added areal mass")
            t["mass"] += np.repeat(t["areas"]/3, 3)*areal_mass
        if core_clearance_m is not None and core_mesh is None:
            raise ValueError("variable contact clearance requires a core mesh")
        clearance = (np.full(len(t["corners"]), m.thickness_m/2) if core_clearance_m is None
                     else vertex_field(core_clearance_m, "core clearance"))
        self.core_clearance = array(clearance, float)
        self.q=array(t['corners'],wp.vec3);self.rest=wp.clone(self.q);self.old=wp.clone(self.q);self.v=wp.zeros_like(self.q)
        self.external_force=wp.zeros_like(self.q)
        self.inverse_mass=array(1./t['mass'],float);self.area=array(np.repeat(t['areas']/3,3),float)
        self.original_ids=array(t['original_ids'],int);self.pairs=array(t['pairs'],wp.vec2i)
        self.edge_faces=array(t['edge_faces'],wp.vec2i);self.sign=array(t['normal_sign'],float)
        self.edge_lengths=array(t['edge_lengths'],float)
        strength=np.ones(len(vertices)) if reinforcement is None else np.asarray(reinforcement,dtype=float)
        if strength.shape!=(len(vertices),) or not np.isfinite(strength).all() or np.any(strength<=0):
            raise ValueError('one positive finite reinforcement factor per material vertex required')
        # Scalars retain the uniform-material path. Nodal fields are sampled
        # on the rest mesh, independently of grip position and damage history.
        scales = {} if material_scales is None else material_scales
        allowed = {"membrane", "bending", "strength", "fracture_energy", "adhesion"}
        if set(scales) - allowed:
            raise ValueError(f"unknown shell material scales: {set(scales) - allowed}")
        for name, values in scales.items():
            values = np.asarray(values, dtype=float)
            if values.shape != (len(vertices),) or not np.isfinite(values).all() or np.any(values <= 0.):
                raise ValueError(f"{name} needs a positive finite scale at each rest vertex")

        def sample_scale(name, ids):
            if name not in scales:
                return 1.
            return np.asarray(scales[name], dtype=float)[ids].mean(axis=1)

        edge_vertices = t['original_ids'][t['pairs'][:, 0]].reshape(-1, 2)
        d0, df = m.elastic_opening_m, m.failure_opening_m
        if fiber_directions is not None:
            d0, df = directional_thresholds(t, m, fiber_directions, cross_fiber_strength_ratio, cross_fiber_energy_ratio)
        elif np.any(np.asarray(cross_fiber_strength_ratio) != 1.) or np.any(np.asarray(cross_fiber_energy_ratio) != 1.):
            raise ValueError('directional resistance requires fiber directions')
        if fiber_directions is not None or reinforcement is not None or "strength" in scales or "fracture_energy" in scales:
            scale = strength[edge_vertices].mean(axis=1)
            peak = sample_scale("strength", edge_vertices)
            # For the bilinear law, peak = K*d0 and fracture work = peak*df/2.
            d0 = d0 * scale * peak
            df = df * scale * sample_scale("fracture_energy", edge_vertices) / peak
            if np.any(df <= d0):
                raise ValueError("local failure opening must exceed local elastic opening")
            d0, df = array(d0, float), array(df, float)
        self.edge_d0, self.edge_df = d0, df
        self.interface_d0,self.interface_df=map(float,interface_openings_m)
        if not 0 < self.interface_d0 < self.interface_df < math.inf:
            raise ValueError('invalid interface opening thresholds')
        self.grip_k=float(grip_stiffness_n_m);self.escape=float(escape_distance_m)
        if not all(math.isfinite(x) and x>0 for x in (self.grip_k,self.escape)):
            raise ValueError('positive finite grip stiffness and escape distance required')
        weights=np.ones(len(vertices)) if bond_weights is None else np.asarray(bond_weights)
        if weights.shape!=(len(vertices),) or not np.isfinite(weights).all() or np.any((weights<0)|(weights>1)):
            raise ValueError('one adhesion weight in [0,1] per vertex required')
        self.bond_weight=array(weights[t['original_ids']],float)
        self.bond_stiffness_weight = self.bond_weight
        if "adhesion" in scales:
            self.bond_stiffness_weight = array((weights * scales["adhesion"])[t["original_ids"]], float)
        self.core_mesh=None
        self.mesh_points=wp.empty(0,dtype=wp.vec3,device=self.device)
        self.mesh_normals=self.mesh_points
        self.rest_normals=self.mesh_points
        if core_mesh is not None:
            cv,cf=core_mesh
            self.core_mesh=wp.Mesh(points=array(cv,wp.vec3),indices=array(np.asarray(cf).ravel(),int))
            self.mesh_points=wp.zeros_like(self.q);self.mesh_normals=wp.zeros_like(self.q)
            self.rest_normals=wp.empty_like(self.q)
            n = len(self.q)
            wp.launch(_mesh_planes, (1, n), inputs=[
                self.q.reshape((1, n)), self.core_pose.reshape((1, 1)), self.core_mesh.id,
                self.mesh_points.reshape((1, n)), self.rest_normals.reshape((1, n)),
            ], device=self.device)
        self.lengths=array(t['lengths'],wp.vec3)
        membrane=m.young_modulus_pa*m.thickness_m*t['areas'][:,None]/(3*t['lengths']**2)
        if not math.isfinite(fiber_stretch_ratio) or fiber_stretch_ratio<=0:
            raise ValueError('fiber stretch ratio must be positive and finite')
        if fiber_stretch_ratio!=1.:
            if fiber_directions is None:
                raise ValueError('fiber reinforcement requires a face tangent field')
            field=np.asarray(fiber_directions)/np.linalg.norm(fiber_directions,axis=1,keepdims=True)
            tri=t['vertices'][t['faces']]
            directions=(tri[:,[1,2,0]]-tri)/t['lengths'][:,:,None]
            alignment=np.einsum('fei,fi->fe',directions,field)
            membrane*=1.+(fiber_stretch_ratio-1.)*alignment**4
        membrane*=strength[t['faces']].mean(axis=1)[:,None]
        if "membrane" in scales:
            membrane *= sample_scale("membrane", t['faces'])[:, None]
        self.triangle_stiffness=array(membrane,wp.vec3)
        self.weld_areas=array(np.repeat(t['edge_lengths']*m.thickness_m/2,2),float)
        self.angles=array(t['rest_angles'],float)
        rigidity=m.bending_scale*m.young_modulus_pa*m.thickness_m**3/(12*(1-m.poisson_ratio**2))
        rigidity *= sample_scale("bending", edge_vertices)
        self.bending_stiffness=array(rigidity*t['edge_lengths']**2/(t['areas'][t['edge_faces']].sum(1)),float)
        self.colors=[array(rows,int) for rows in t['colors']]
        self.damage=wp.zeros(len(t['pairs']),dtype=float,device=self.device);self.history=wp.zeros_like(self.damage)
        self.interface_damage=wp.zeros(len(self.q),dtype=float,device=self.device);self.interface_history=wp.zeros_like(self.interface_damage)
        self.triangle_lambda=wp.zeros(len(faces),dtype=wp.vec3,device=self.device)
        self.weld_lambda=wp.zeros(len(t['pairs']),dtype=wp.vec3,device=self.device)
        self.hinge_lambda=wp.zeros(len(t['edge_faces']),dtype=float,device=self.device)
        self.previous_edge_damage=wp.zeros_like(self.hinge_lambda);self.bending_damage_release=wp.zeros_like(self.hinge_lambda)
        self.tool=wp.zeros(tool_count,dtype=wp.vec3,device=self.device);self.phase=wp.zeros(tool_count,dtype=int,device=self.device)
        self.tool_rotation=wp.array(np.tile([0.,0.,0.,1.],(tool_count,1)),dtype=wp.quat,device=self.device)
        self.captured=wp.zeros(len(self.q),dtype=int,device=self.device);self.offset=wp.zeros_like(self.q)
        self.grip_owner=wp.zeros(len(self.q),dtype=int,device=self.device)
        self.grip_count=wp.zeros(tool_count,dtype=int,device=self.device);self.grip_lambda=wp.zeros_like(self.q)
        self.foundation_lambda=wp.zeros(len(self.q),dtype=float,device=self.device)
        self.interface_lambda=wp.zeros_like(self.q);self.pad_lambda=wp.zeros(len(self.q)*tool_count,dtype=float,device=self.device)
        self.statistics=wp.zeros(1,dtype=float,device=self.device);self.error=wp.zeros(1,dtype=int,device=self.device)
        self.original_pairs=array(t['original_pairs'],wp.vec2i);self.contact_ready=wp.zeros(len(t['original_pairs']),dtype=int,device=self.device)
        self.correction = wp.zeros_like(self.q)
        self.worlds = _ShellRows(self, num_envs)
        if self.self_contact:
            pairs = t['original_pairs'].reshape(-1, 2)
            indices = np.arange(len(pairs), dtype=np.int32)
            # Keep both endpoints interleaved before the stable grouping.
            # Sorting separate endpoint lists would visit higher-index
            # neighbors first and change the floating-point contact sum.
            vertices = pairs.ravel()
            order = np.argsort(vertices, kind="stable")
            start = np.zeros(len(self.q) + 1, dtype=np.int32)
            start[1:] = np.cumsum(np.bincount(vertices, minlength=len(self.q)))
            slots = np.column_stack((pairs[:, ::-1].ravel(), np.repeat(indices, 2)))
            self._contact_start = array(start, int)
            self._contact_neighbors = array(slots[order], wp.vec2i)
            # HashGrid.build uploads a grid descriptor each substep in Warp
            # 1.20. Keep even the broad phase device-only. Four or more
            # cells per axis give 27 distinct neighboring bins after wrapping.
            self._side = 1 << max(2, int(math.log2(6 * len(self.q)) / 3))
            bins = num_envs * self._side ** 3
            capacity = 2 * num_envs * len(self.q)  # radix sort scratch
            if max(bins, capacity) >= 2**31:
                raise ValueError("shell self-contact grid exceeds int32 index capacity")
            self._keys = wp.empty(capacity, dtype=int, device=self.device)
            self._ids = wp.empty_like(self._keys)
            self._bounds = wp.empty((bins, 2), dtype=int, device=self.device)
        self.time=0.;self._graph=None;self._warm=False

    def world_view(self, world):
        """Select a single world for recording or validation."""
        if not 0 <= world < self.num_envs:
            raise IndexError(world)
        view = copy(self)
        self.worlds.bind(view, world)
        return view

    def reset(self):
        self.worlds.reset()
        self.time = 0.0

    def reset_tool_patch(self, pad):
        """Begin a fresh contact acquisition after releasing this tool."""
        if not 0 <= pad < len(self.tool):
            raise ValueError('invalid tool index')
        wp.launch(_reset_tool_patch, (self.num_envs, len(self.q)), inputs=[
            pad, self.worlds.grip_owner, self.worlds.captured, self.worlds.grip_count,
        ], device=self.device)

    def _advance(self):
        dt = self.dt / self.substeps
        m = self.material
        b = self.worlds
        for _ in range(self.substeps):
            for accumulator in (b.triangle_lambda, b.weld_lambda, b.hinge_lambda, b.grip_lambda,
                                b.foundation_lambda, b.interface_lambda, b.pad_lambda):
                accumulator.zero_()
            wp.launch(_predict, (self.num_envs, len(self.q)), inputs=[
                b.q, b.v, b.old, self.inverse_mass, b.external_force, dt, self.gravity,
                self.velocity_damping_s_inv,
            ], device=self.device)
            if self.core_mesh is not None:
                wp.launch(_mesh_planes, (self.num_envs, len(self.q)), inputs=[
                    b.q, b.core_pose, self.core_mesh.id, b.mesh_points, b.mesh_normals,
                ], device=self.device)
            for _ in range(self.iterations):
                wp.launch(_triangles, (self.num_envs, len(self.topology['faces'])), inputs=[
                    b.q, self.inverse_mass, self.lengths, self.triangle_stiffness, b.triangle_lambda, dt,
                ], device=self.device)
                for rows in self.colors:
                    wp.launch(_cohesive, (self.num_envs, len(rows)), inputs=[
                        b.q, self.inverse_mass, self.pairs, rows, self.weld_areas, b.damage,
                        m.cohesive_stiffness_pa_m, b.weld_lambda, dt,
                    ], device=self.device)
                    wp.launch(_hinges, (self.num_envs, len(rows)), inputs=[
                        b.q, self.inverse_mass, rows, self.edge_faces, self.angles, self.bending_stiffness,
                        b.damage, b.hinge_lambda, dt,
                    ], device=self.device)
                wp.launch(_contact, (self.num_envs, len(self.q)), inputs=[
                    b.q, self.inverse_mass, self.area, self.rest, self.center, self.flesh_radii, b.core_pose,
                    m.thickness_m / 2, self.floor_z, self.foundation_modulus, self.adhesion_stiffness,
                    self.interface_d0, self.interface_df, b.interface_history, b.interface_damage,
                    b.foundation_lambda, b.interface_lambda, b.pad_lambda, b.preload, b.tool, b.tool_rotation,
                    b.phase, self.tool_radii, b.captured, b.grip_owner, b.offset, b.grip_count, dt,
                    b.statistics, self.interface_shear, int(self.core_mesh is not None), b.mesh_points,
                    b.mesh_normals, self.rest_normals, self.bond_stiffness_weight, self.core_clearance,
                ], device=self.device)
                wp.launch(_grip, (self.num_envs, len(self.q)), inputs=[
                    b.q, self.inverse_mass, b.tool, b.tool_rotation, b.phase, b.preload, self.grip_k, 1.0,
                    self.escape, b.captured, b.grip_owner, b.offset, b.grip_count, b.grip_lambda, dt,
                ], device=self.device)
            wp.launch(_fracture_from_traction, (self.num_envs, len(self.damage)), inputs=[
                b.q, self.pairs, self.edge_faces, self.sign, self.weld_areas, b.weld_lambda, b.hinge_lambda,
                self.edge_lengths, b.previous_edge_damage, m.thickness_m, m.cohesive_stiffness_pa_m, dt,
                b.history, b.damage, self.edge_d0, self.edge_df,
            ], device=self.device)
            if self.couple_edge_samples:
                wp.launch(_edge_envelope, (self.num_envs, len(self.hinge_lambda)), inputs=[
                    b.damage, b.history,
                ], device=self.device)
            wp.launch(_bending_release, (self.num_envs, len(self.hinge_lambda)), inputs=[
                b.damage, b.previous_edge_damage, self.bending_stiffness, b.hinge_lambda, dt,
                b.bending_damage_release,
            ], device=self.device)
            if self.self_contact:
                radius = m.thickness_m / 2
                n = self.num_envs * len(self.q)
                wp.launch(_contact_keys, b.q.shape, inputs=[
                    b.q, radius, self._side, self._keys, self._ids,
                ], device=self.device)
                wp.utils.radix_sort_pairs(self._keys, self._ids, n)
                self._bounds.zero_()
                wp.launch(_contact_ranges, n, inputs=[self._keys, n, self._bounds], device=self.device)
                wp.launch(_self_contact, b.q.shape, inputs=[
                    b.q, self.inverse_mass, self.original_ids, self.rest,
                    self._ids, self._bounds, self._side, radius, b.correction,
                ], device=self.device)
                wp.launch(_same_vertex_contact, b.q.shape, inputs=[
                    b.q, self.inverse_mass, self._contact_start, self._contact_neighbors,
                    b.contact_ready, radius, b.correction,
                ], device=self.device)
                wp.launch(_apply_contact, (self.num_envs, len(self.q)), inputs=[
                    b.q, b.correction,
                ], device=self.device)
            wp.launch(_finish, (self.num_envs, len(self.q)), inputs=[
                b.q, b.old, b.v, dt, b.error,
            ], device=self.device)

    def step(self):
        if not self._warm:
            self._advance();self._warm=True
        else:
            if self._graph is None:
                with wp.ScopedCapture(device=self.device) as capture:self._advance()
                self._graph=capture.graph
            wp.capture_launch(self._graph)
        self.time+=self.dt

    def reading(self):
        """Explicit host diagnostics, with no task-success claim."""
        q=self.q.numpy();damage=self.damage.numpy();pairs=self.topology['pairs']
        if self.error.numpy()[0]:raise RuntimeError('nonfinite fracture-shell state')
        tri=q.reshape(-1,3,3);lengths=np.linalg.norm(tri[:,[1,2,0]]-tri[:,[0,1,2]],axis=2)
        broken=damage.reshape(-1,2).min(1)>=1.-1e-6
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components
        links=self.topology['edge_faces'][~broken]
        graph=coo_matrix((np.ones(2*len(links)),(np.r_[links[:,0],links[:,1]],np.r_[links[:,1],links[:,0]])),shape=(len(tri),len(tri)))
        component_count,labels=connected_components(graph,directed=False)
        component_areas=np.bincount(labels,weights=self.topology['areas'])
        m=self.material;kappa=self.history.numpy();d0=m.elastic_opening_m;df=m.failure_opening_m
        from scipy.spatial.transform import Rotation
        pose=self.core_pose.numpy()[0];local=Rotation.from_quat(pose[3:]).inv().apply(q-pose[:3])-np.asarray(self.center)
        radii=np.asarray(self.flesh_radii);scaled=local/radii;levels=np.linalg.norm(scaled,axis=1)
        reference=np.linalg.norm((self.topology['corners']-np.asarray(self.center))/radii,axis=1)
        depth=(reference-levels)*levels/np.maximum(np.linalg.norm(scaled/radii,axis=1),1e-20)
        if self.core_mesh is not None:
            n = len(self.q)
            wp.launch(_mesh_planes, (1, n), inputs=[
                self.q.reshape((1, n)), self.core_pose.reshape((1, 1)), self.core_mesh.id,
                self.mesh_points.reshape((1, n)), self.mesh_normals.reshape((1, n)),
            ], device=self.device)
            depth=self.core_clearance.numpy()-np.sum((q-self.mesh_points.numpy())*self.mesh_normals.numpy(),axis=1)
        if isinstance(self.edge_d0,wp.array):
            d0=np.repeat(self.edge_d0.numpy(),2);df=np.repeat(self.edge_df.numpy(),2)
        peak=m.cohesive_stiffness_pa_m*d0
        h=self.dt/self.substeps;owners=self.grip_owner.numpy();forces=np.linalg.norm(self.grip_lambda.numpy(),axis=1)/h**2
        openings=np.linalg.norm(q[pairs[:,1]]-q[pairs[:,0]],axis=1)
        intact=damage<1.-1e-6
        normals=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]);normals/=np.maximum(np.linalg.norm(normals,axis=1,keepdims=True),1e-20)
        ef=self.topology['edge_faces'];angles=np.arccos(np.clip(np.einsum('ij,ij->i',normals[ef[:,0]],normals[ef[:,1]]),-1.,1.))
        x=np.minimum(kappa,df)
        work=np.where(x<=d0,.5*m.cohesive_stiffness_pa_m*x*x,
            .5*peak*d0+peak/(df-d0)*(df*(x-d0)-.5*(x*x-d0*d0)))
        dissipation=np.maximum(work-.5*(1-damage)*m.cohesive_stiffness_pa_m*kappa*kappa,0.)
        active_interface=self.bond_weight.numpy()>0.
        detached=self.interface_damage.numpy()>=1.-1e-6
        return dict(time_s=self.time,finite=bool(np.isfinite(q).all()),
            broken_edges=int(broken.sum()),edge_count=len(broken),maximum_damage=float(damage.max()),
            broken_length_m=float(self.topology['edge_lengths'][broken].sum()),
            maximum_weld_opening_m=float(openings.max()),
            maximum_intact_weld_opening_m=float(openings[intact].max(initial=0.)),
            maximum_intact_bending_change_rad=float(np.abs(angles[~broken]-self.topology['rest_angles'][~broken]).max(initial=0.)),
            maximum_history_opening_m=float(kappa.max(initial=0.)),
            maximum_triangle_edge_ratio=float((lengths/self.topology['lengths']).max()),
            components=int(component_count),component_area_fractions=sorted((component_areas/component_areas.sum()).tolist(),reverse=True),
            constitutive_dissipation_j=float(np.sum(dissipation*np.repeat(self.topology['edge_lengths']*m.thickness_m/2,2))),
            bending_damage_release_j=float(self.bending_damage_release.numpy().sum()),
            captured_vertices=int(self.grip_count.numpy().sum()),captured_by_tool=self.grip_count.numpy().tolist(),active_grip_vertices=int((self.captured.numpy()==1).sum()),
            grip_force_by_tool_n=np.bincount(owners,weights=forces,minlength=len(self.tool)).tolist(),
            interface_detached_fraction=float(np.mean(detached[active_interface])) if active_interface.any() else 0.,
            maximum_flesh_indentation_m=float(self.statistics.numpy()[0]),
            current_maximum_flesh_indentation_m=float(np.maximum(depth,0.).max(initial=0.)),
            mass_kg=float(self.topology['mass'].sum()),
            limitations=['synthetic material coefficients','mesh-edge crack paths','effective compliant flesh foundation',
                'effective contact-acquired finite grip','particle self contact without face/edge CCD'])
